#!/usr/bin/env bash
# Graph sweep: fixed MTP 3/1/4 and effective static fraction 0.803.
# Compare Graph BS8/16 against the archived BS4 baseline.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
ROOT="$PWD"

ulimit -c 0
test -s start_v8_graph.sh
test -s bench_v8_graph.sh
test -s graph_bs4_baseline.csv
sha256sum -c graph_sweep.sha256

mkdir -p bench_mtp bench_graph batch_logs
exec 9>bench_mtp/.sweep.lock
flock -n 9 || { echo "STOP: another MTP sweep owns the lock"; exit 1; }

export MTP_SWEEP_ID="$(date +%Y%m%d_%H%M%S_%N)"
OUT="$ROOT/bench_graph/$MTP_SWEEP_ID"
mkdir "$OUT"
printf '%s\n' "$OUT" > bench_graph/latest_dir.txt
printf '%s\n' "$$" > "$OUT/sweep.pid"
sha256sum start_v8_graph.sh bench_v8_graph.sh run_v8_graph_sweep.sh graph_bs4_baseline.csv > "$OUT/script.sha256"
cp graph_bs4_baseline.csv "$OUT/"
RUN=""
G=""

finish() {
    local rc=$?
    if [[ -n "$RUN" && -n "$G" && -f "$RUN/server.log" ]]; then
        cp "$RUN/server.log" "$OUT/graph_bs${G}_full_server.log" || true
    fi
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
    limit=$((SECONDS + 3600))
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

echo "========== V8 GRAPH SWEEP START =========="
date
echo "SWEEP_RESULT_DIR=$OUT"
echo "Only run with exclusive access to the HCU; no other benchmarks."

# Existing BS4 data is the reference; only vary Graph Max BS.
S=3
K=1
D=4

for G in 8 16; do
    echo "========== GRAPH CONFIG BS$G MTP $S/$K/$D =========="
    stop_v8_text
    port_free
    hy-smi
    RUN=""
    bash start_v8_graph.sh "$S" "$K" "$D" "$G" 9>&-
    RUN="$(cat runtime/latest_dir.txt)"
    printf '%s\t%s\t%s\t%s\t%s\n' "$G" "$S" "$K" "$D" "$RUN" >> "$OUT/runtime_index.tsv"
    wait_ready
    cp "$RUN/server.log" "$OUT/graph_bs${G}_startup_server.log"
    curl -fsS --max-time 30 http://127.0.0.1:30000/server_info \
        > "$OUT/graph_bs${G}_startup_info.json"
    for L in 128 512; do
        for C in 1 4 8 16; do
            echo "TEST: GRAPH BS$G MTP $S/$K/$D $L/$L C$C"
            bash bench_v8_graph.sh v8_text "$L" "$L" "$C" 3 "$S" "$K" "$D" "$G"
            echo "COMPLETED: GRAPH BS$G $L/$L C$C"
        done
    done
    cp "$RUN/server.log" "$OUT/graph_bs${G}_full_server.log"
done

python3 - "$OUT" <<'PY'
import csv, json, sys, re, statistics
from pathlib import Path
root = Path(sys.argv[1])
with (root / "graph_bs4_baseline.csv").open() as f:
    baseline = {(int(x["input_len"]), int(x["concurrency"])): x
                for x in csv.DictReader(f)}
rows = []
for p in sorted(root.glob("g*/summary.json")):
    d = json.loads(p.read_text())
    assert d["valid"] and d["clean_rounds"] == 3, p
    assert d["input_len"] == d["output_len"]
    cfg = d["mtp_config"]
    assert (cfg["speculative_num_steps"], cfg["speculative_eagle_topk"],
            cfg["speculative_num_draft_tokens"]) == (3, 1, 4)
    assert abs(cfg["mem_fraction_static"] - 0.803) < 1e-8
    g = cfg["cuda_graph_max_bs_decode"]
    l, c = d["input_len"], d["max_concurrency"]
    m = d["median"]
    b = baseline[(l, c)]
    server = json.loads((p.parent / "server_info_before.json").read_text())
    caps = [x["effective_max_running_requests_per_dp"]
            for x in server.get("internal_states", [])
            if isinstance(x.get("effective_max_running_requests_per_dp"), int)]
    log = (p.parent / "measurement_server.log").read_text()
    samples = re.findall(r"Decode batch,.*?cuda graph: (True|False)", log)
    rates = [r["output_throughput"] for r in d["rounds"]]
    rows.append({
        "graph_bs": g, "steps": 3, "topk": 1, "draft_tokens": 4,
        "input_len": l, "output_len": l, "concurrency": c,
        "output_throughput": m["output_throughput"],
        "baseline_bs4_throughput": float(b["output_throughput"]),
        "gain_vs_bs4_pct": (m["output_throughput"] / float(b["output_throughput"]) - 1)*100,
        "mean_ttft_ms": m["mean_ttft_ms"], "mean_tpot_ms": m["mean_tpot_ms"],
        "mean_e2e_latency_ms": m["mean_e2e_latency_ms"], "p95_tpot_ms": m["p95_tpot_ms"],
        "accept_length": m["accept_length"], "token_capacity": cfg["max_total_num_tokens"],
        "effective_max_requests": min(caps),
        "graph_true_samples": samples.count("True"),
        "graph_false_samples": samples.count("False"),
        "throughput_range_pct": (max(rates)-min(rates))/statistics.median(rates)*100,
        "source_dir": str(p.parent),
    })
assert len(rows) == 16
assert {(r["graph_bs"], r["input_len"], r["concurrency"]) for r in rows} == {
    (g,l,c) for g in (8,16) for l in (128,512) for c in (1,4,8,16)
}
rows.sort(key=lambda r: (r["input_len"], r["concurrency"], r["graph_bs"]))
with (root / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"BS{r['graph_bs']} {r['input_len']}/{r['output_len']} C{r['concurrency']} "
          f"throughput={r['output_throughput']:.3f} tok/s "
          f"gain_vs_BS4={r['gain_vs_bs4_pct']:+.2f}% "
          f"TPOT={r['mean_tpot_ms']:.3f} ms "
          f"graph_samples={r['graph_true_samples']}/{r['graph_false_samples']} "
          f"capacity={r['token_capacity']} req_cap={r['effective_max_requests']}")
PY

echo "========== ALL V8 GRAPH SWEEP BENCHMARKS PASS =========="
echo "Last candidate remains running; it is not necessarily the winner."
date
