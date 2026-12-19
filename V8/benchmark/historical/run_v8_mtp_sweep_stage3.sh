#!/usr/bin/env bash
# Phase 3: fixed top-k=1, fixed Graph BS4, same client and model as the
# historical scaling benchmark. Do not modify the original launcher or source.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
ROOT="$PWD"

ulimit -c 0
test -s start_v8.sh
test -s bench_v8_mtp.sh

mkdir -p bench_mtp batch_logs
exec 9>bench_mtp/.sweep.lock
flock -n 9 || { echo "STOP: another MTP sweep owns the lock"; exit 1; }

export MTP_SWEEP_ID="$(date +%Y%m%d_%H%M%S_%N)"
OUT="$ROOT/bench_mtp/$MTP_SWEEP_ID"
mkdir "$OUT"
printf '%s\n' "$OUT" > bench_mtp/latest_dir.txt
printf '%s\n' "$OUT" > bench_mtp/latest_stage3_dir.txt
printf '%s\n' "$$" > "$OUT/sweep.pid"
sha256sum start_v8.sh bench_v8_mtp.sh > "$OUT/script.sha256"

finish() {
    local rc=$?
    printf 'exit_code=%s\n' "$rc" > "$OUT/status.txt"
    echo "SWEEP_RESULT_DIR=$OUT"
    if (( rc != 0 )); then
        echo "SWEEP_FAILED: inspect the log and the current service before retrying."
    fi
}
trap finish EXIT

# Only stop a verifiably owned V8 text service. Never kill arbitrary PIDs,
# other model services, or use a broad pkill.
stop_v8_text() {
    local ptr="$ROOT/runtime/latest_dir.txt"
    [[ -s "$ptr" ]] || return 0
    local run pid
    run="$(cat "$ptr")"
    [[ -s "$run/server.pid" ]] || return 0
    pid="$(cat "$run/server.pid")"
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    (( pid > 1 )) || return 1
    if ! kill -0 "$pid" 2>/dev/null; then
        if kill -0 -- "-$pid" 2>/dev/null; then
            echo "STOP: stale launcher with a live process group $pid; inspect manually."
            return 1
        fi
        return 0
    fi

    python3 - "$pid" "$run" "$ROOT" <<'PY'
import os, sys
from pathlib import Path
pid, run, root = sys.argv[1:]
p = Path("/proc") / pid
cmd = p.joinpath("cmdline").read_bytes().split(b"\0")
env = dict(x.split(b"=", 1) for x in p.joinpath("environ").read_bytes().split(b"\0") if b"=" in x)
assert b"sglang.launch_server" in cmd, "stale/unrelated PID"
assert env.get(b"SENSENOVA_AB_RUN_ID") == run.encode(), "unrelated run ID"
assert env.get(b"PYTHONPATH") == (root + "/python").encode(), "unexpected source"
assert b"--enable-multimodal" not in cmd, "not the text service"
assert os.getpgid(int(pid)) == int(pid), "process group mismatch"
print("VERIFIED_V8_TEXT_PID=" + pid)
PY
    kill -TERM -- "-$pid"
    for ((i=0; i<60; i++)); do
        if ! kill -0 -- "-$pid" 2>/dev/null; then
            echo "V8_STOPPED_PID=$pid"
            return 0
        fi
        sleep 2
    done
    echo "STOP: V8 process group did not exit; inspect manually."
    return 1
}

port_free() {
    python3 - <<'PY'
import socket
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 30000))
print("PORT_30000_FREE=True")
PY
}

wait_ready() {
    local run pid limit
    run="$(cat runtime/latest_dir.txt)"
    pid="$(cat "$run/server.pid")"
    limit=$((SECONDS + 900))
    while (( SECONDS < limit )); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "STARTUP_FAILED: $run"
            tail -n 100 "$run/server.log" || true
            return 1
        fi
        if grep -q 'The server is fired up and ready to roll' "$run/server.log" &&
           curl -fsS --max-time 5 http://127.0.0.1:30000/health >/dev/null; then
            echo "V8_READY=$run"
            return 0
        fi
        sleep 3
    done
    echo "STARTUP_TIMEOUT: $run"
    tail -n 80 "$run/server.log" || true
    return 1
}

echo "========== V8 MTP SWEEP START =========="
date
echo "SWEEP_RESULT_DIR=$OUT"
echo "Only run with exclusive access to the HCU; no other benchmarks."

# Re-test the reference configuration on this container, then vary steps.
# These are candidate configurations, not claims of support in the local fork.
for S in 2 3; do
    K=1
    D=$((S+1))
    echo "========== MTP CONFIG $S/$K/$D =========="
    stop_v8_text
    port_free
    hy-smi
    bash start_v8.sh "$S" "$K" "$D" 9>&-
    wait_ready
    RUN="$(cat runtime/latest_dir.txt)"
    printf '%s\t%s\t%s\t%s\n' "$S" "$K" "$D" "$RUN" >> "$OUT/runtime_index.tsv"

    for C in 1 2 4 8 16; do
        echo "TEST: MTP $S/$K/$D 128/128 C$C"
        bash bench_v8_mtp.sh v8_text 128 128 "$C" 3 "$S" "$K" "$D"
        echo "COMPLETED: MTP $S/$K/$D 128/128 C$C"
    done
done

python3 - "$OUT" <<'PY'
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for p in sorted(root.glob("s*/summary.json")):
    d = json.loads(p.read_text())
    if not d.get("valid") or d.get("clean_rounds") != 3:
        continue
    assert (d["input_len"], d["output_len"]) == (128, 128)
    cfg = d["mtp_config"]
    m = d["median"]
    s, k, n = [cfg[x] for x in ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")]
    server = json.loads((p.parent / "server_info_before.json").read_text())
    caps = [x["effective_max_running_requests_per_dp"] for x in server.get("internal_states", []) if isinstance(x.get("effective_max_running_requests_per_dp"), int)]
    rows.append({
        "steps": s, "topk": k, "draft_tokens": n, "concurrency": d["max_concurrency"],
        "output_throughput": m["output_throughput"], "mean_ttft_ms": m["mean_ttft_ms"],
        "mean_tpot_ms": m["mean_tpot_ms"], "mean_e2e_latency_ms": m["mean_e2e_latency_ms"],
        "p95_tpot_ms": m["p95_tpot_ms"], "accept_length": m["accept_length"],
        "token_capacity": cfg["max_total_num_tokens"], "effective_max_requests": min(caps),
        "source_dir": str(p.parent)
    })
assert {(r["steps"], r["concurrency"]) for r in rows} == {(s,c) for s in (2,3) for c in (1,2,4,8,16)}
assert len(rows) == 10
rows.sort(key=lambda r:(r["concurrency"],r["steps"]))
with (root / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("========== MTP COMPARISON ==========")
for r in rows:
    b = next(x for x in rows if x["steps"] == 2 and x["concurrency"] == r["concurrency"])
    gain = (r["output_throughput"]/b["output_throughput"]-1)*100
    a = r["accept_length"]
    print(f"{r['steps']}/{r['topk']}/{r['draft_tokens']} C{r['concurrency']} "
          f"throughput={r['output_throughput']:.3f} tok/s "
          f"gain_vs_2_1_3={gain:+.2f}% "
          f"TPOT={r['mean_tpot_ms']:.3f} ms "
          f"accept={a if a is not None else 'N/A'} "
          f"capacity={r['token_capacity']} req_cap={r['effective_max_requests']}")
PY

echo "========== ALL V8 MTP SWEEP BENCHMARKS PASS =========="
echo "Last candidate remains running; it is not necessarily the winner."
date
