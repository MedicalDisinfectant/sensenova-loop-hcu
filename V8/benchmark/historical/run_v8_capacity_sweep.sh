#!/usr/bin/env bash
# Capacity sweep: fixed MTP 3/1/4, static fraction 0.803,
# explicit 100 Mamba cache slots; compare Graph BS16 and BS32.
# Archived auto-cache BS16 results are a reference, not fresh measurements.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
ROOT="$PWD"

ulimit -c 0
test -s start_v8_capacity.sh
test -s bench_v8_capacity.sh
test -s capacity_bs16_baseline.csv
sha256sum -c capacity_sweep.sha256

mkdir -p bench_mtp bench_capacity batch_logs
exec 9>bench_mtp/.sweep.lock
flock -n 9 || { echo "STOP: another MTP sweep owns the lock"; exit 1; }

export MTP_SWEEP_ID="$(date +%Y%m%d_%H%M%S_%N)"
OUT="$ROOT/bench_capacity/$MTP_SWEEP_ID"
mkdir "$OUT"
printf '%s\n' "$OUT" > bench_capacity/latest_dir.txt
printf '%s\n' "$$" > "$OUT/sweep.pid"
sha256sum start_v8_capacity.sh bench_v8_capacity.sh run_v8_capacity_sweep.sh capacity_bs16_baseline.csv > "$OUT/script.sha256"
cp capacity_bs16_baseline.csv "$OUT/"
RUN=""
G=""

finish() {
    local rc=$?
    if [[ -n "$RUN" && -n "$G" && -f "$RUN/server.log" ]]; then
        cp "$RUN/server.log" "$OUT/capacity_g${G}_full_server.log" || true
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

echo "========== V8 CAPACITY SWEEP START =========="
date
echo "SWEEP_RESULT_DIR=$OUT"
echo "Only run with exclusive access to the HCU; no other benchmarks."

# Keep the original requested max-running-requests=64 and state dtype.
# Stage A changes cache allocation only; Stage B changes Graph coverage only.
S=3
K=1
D=4
M=100

for G in 16 32; do
    RUN=""
    echo "========== CAPACITY CONFIG MAMBA$M GRAPH BS$G =========="
    stop_v8_text
    port_free
    hy-smi | tee "$OUT/capacity_g${G}_prelaunch_smi.txt"
    bash start_v8_capacity.sh "$S" "$K" "$D" "$G" "$M" 9>&-
    RUN="$(cat runtime/latest_dir.txt)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$M" "$G" "$S" "$K" "$D" "$RUN" >> "$OUT/runtime_index.tsv"
    wait_ready
    cp "$RUN/server.log" "$OUT/capacity_g${G}_startup_server.log"
    curl -fsS --max-time 30 http://127.0.0.1:30000/server_info > "$OUT/capacity_g${G}_startup_info.json"
    hy-smi | tee "$OUT/capacity_g${G}_ready_smi.txt"

    # Fail closed before submitting high-concurrency traffic.
    python3 - "$OUT" "$G" "$M" <<'PY'
import json, sys, re
from pathlib import Path
root = Path(sys.argv[1])
g, m = map(int, sys.argv[2:])
x = json.loads((root / f"capacity_g{g}_startup_info.json").read_text())
states = x["internal_states"]
caps = [s["effective_max_running_requests_per_dp"] for s in states]
assert caps and min(caps) >= 32, caps
assert x["max_mamba_cache_size"] == m
assert all(s["max_mamba_cache_size"] == m for s in states)
assert x["mamba_ssm_dtype"] is None
assert abs(x["mamba_full_memory_ratio"] - 0.9) < 1e-8
assert abs(x["mem_fraction_static"] - 0.803) < 1e-8
assert x["max_total_num_tokens"] >= 100000, x["max_total_num_tokens"]
assert x["max_running_requests"] == 64
assert (x["speculative_num_steps"], x["speculative_eagle_topk"],
        x["speculative_num_draft_tokens"]) == (3,1,4)
decode = x["cuda_graph_config"]["decode"]
assert x["cuda_graph_max_bs_decode"] == g
assert decode["backend"] == "full" and decode["max_bs"] == g and g in decode["bs"], decode
assert not x.get("disable_decode_cuda_graph")
log = (root / f"capacity_g{g}_startup_server.log").read_text()
free = re.findall(r"Capture draft extend CUDA graph end[^\n]*?avail mem=([0-9.]+) GB", log)
assert free, "missing post-capture free-memory measurement"
assert float(free[-1]) >= 4.0, ("post-capture available GB", free[-1])
assert not re.search(r"Traceback|\bERROR\b", log), "startup error marker"
assert not re.search(r"out of memory", log, re.I), "startup OOM marker"
print("CAPACITY_PREFLIGHT_PASS=True",
      "effective_requests=", min(caps), "kv_tokens=", x["max_total_num_tokens"],
      "post_capture_avail_gb=", free[-1], "capture_bs=", decode["bs"])
PY

    if [[ "$G" == 16 ]]; then
        CASES=("512:16" "512:32")
    else
        CASES=("512:1" "512:16" "512:24" "512:32" "128:16" "128:32")
    fi
    for CASE in "${CASES[@]}"; do
        L="${CASE%:*}"
        C="${CASE#*:}"
        echo "TEST: MAMBA$M GRAPH BS$G $L/$L C$C"
        bash bench_v8_capacity.sh v8_text "$L" "$L" "$C" 3 "$S" "$K" "$D" "$G" "$M"
        echo "COMPLETED: MAMBA$M GRAPH BS$G $L/$L C$C"
    done
    cp "$RUN/server.log" "$OUT/capacity_g${G}_full_server.log"
done

python3 - "$OUT" <<'PY'
import csv, json, sys, re, statistics
from pathlib import Path
root = Path(sys.argv[1])
with (root / "capacity_bs16_baseline.csv").open() as f:
    baseline = {(int(r["input_len"]), int(r["concurrency"])): r
                for r in csv.DictReader(f)}
rows = []
for p in sorted(root.glob("m100_g*/summary.json")):
    d = json.loads(p.read_text())
    assert d["valid"] and d["clean_rounds"] == 3, p
    assert d["input_len"] == d["output_len"]
    cfg = d["mtp_config"]
    assert (cfg["speculative_num_steps"], cfg["speculative_eagle_topk"],
            cfg["speculative_num_draft_tokens"]) == (3, 1, 4)
    assert abs(cfg["mem_fraction_static"] - 0.803) < 1e-8
    g = cfg["cuda_graph_max_bs_decode"]
    l, c = d["input_len"], d["max_concurrency"]
    s = json.loads((p.parent / "server_info_before.json").read_text())
    assert s["max_mamba_cache_size"] == 100
    assert s["mamba_ssm_dtype"] is None
    caps = [x["effective_max_running_requests_per_dp"] for x in s["internal_states"]]
    assert min(caps) >= 32
    assert all(x["max_mamba_cache_size"] == 100 for x in s["internal_states"])
    log = (p.parent / "measurement_server.log").read_text()
    samples = re.findall(r"Decode batch,.*?cuda graph: (True|False)", log)
    running = [int(v) for v in re.findall(r"Decode batch,.*?#running-req: (\d+)", log)]
    queue = [int(v) for v in re.findall(r"#queue-req: (\d+)", log)]
    retract = re.findall(r"^.*(?:retracted|retracting|retraction).*$", log, re.I | re.M)
    rates = [r["output_throughput"] for r in d["rounds"]]
    m = d["median"]
    b = baseline.get((l,c))
    rows.append(dict(
        graph_bs=g, mamba_cache_size=100, steps=3, topk=1, draft_tokens=4,
        input_len=l, output_len=l, concurrency=c,
        output_throughput=m["output_throughput"],
        auto_cache_bs16_throughput=float(b["output_throughput"]) if b else None,
        gain_vs_auto_cache_bs16_pct=(100*(m["output_throughput"]/float(b["output_throughput"])-1)) if b else None,
        gain_vs_m100_bs16_pct=None,
        mean_ttft_ms=m["mean_ttft_ms"], mean_tpot_ms=m["mean_tpot_ms"],
        mean_e2e_latency_ms=m["mean_e2e_latency_ms"], p95_tpot_ms=m["p95_tpot_ms"],
        accept_length=m["accept_length"], token_capacity=cfg["max_total_num_tokens"],
        effective_max_requests=min(caps), graph_true_samples=samples.count("True"),
        graph_false_samples=samples.count("False"),
        max_running_req_sample=max(running, default=None),
        max_queue_req_sample=max(queue, default=None),
        retraction_log_matches=len(retract),
        throughput_range_pct=100*(max(rates)-min(rates))/statistics.median(rates),
        source_dir=str(p.parent)
    ))
expected = {(16,512,16), (16,512,32), (32,512,1), (32,512,16),
            (32,512,24), (32,512,32), (32,128,16), (32,128,32)}
assert len(rows) == len(expected)
assert {(r["graph_bs"],r["input_len"],r["concurrency"]) for r in rows} == expected
ref = {(r["input_len"],r["concurrency"]):r["output_throughput"]
       for r in rows if r["graph_bs"] == 16}
for r in rows:
    b = ref.get((r["input_len"],r["concurrency"]))
    if b is not None and r["graph_bs"] == 32:
        r["gain_vs_m100_bs16_pct"] = 100*(r["output_throughput"]/b - 1)
rows.sort(key=lambda r:(r["graph_bs"],r["input_len"],r["concurrency"]))
with (root / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"M100 BS{r['graph_bs']} {r['input_len']}/{r['output_len']} C{r['concurrency']} "
          f"throughput={r['output_throughput']:.3f} tok/s "
          f"TPOT={r['mean_tpot_ms']:.3f} ms "
          f"graph_samples={r['graph_true_samples']}/{r['graph_false_samples']} "
          f"capacity={r['token_capacity']} req_cap={r['effective_max_requests']}")
PY

echo "========== ALL V8 CAPACITY SWEEP BENCHMARKS PASS =========="
echo "Last candidate remains running; not yet approved for production."
date
