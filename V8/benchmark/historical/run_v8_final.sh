#!/usr/bin/env bash
# Run against the existing M100 / BS32 V8 text server. Never restart or kill it.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
ROOT="$PWD"
MODE="${1:-all}"
[[ "$MODE" == all || "$MODE" == check ]] || {
    echo "Usage: bash run_v8_final.sh [all|check]"; exit 2;
}
ulimit -c 0
mkdir -p bench_mtp bench_capacity batch_logs
exec 9>bench_mtp/.sweep.lock
flock -n 9 || { echo "STOP: another sweep owns the lock"; exit 1; }
sha256sum -c final_suite.sha256
echo '157e84aaae4c6b01e36432d5257e2dc15a2caf3e3433972c5e5ba63680e2c4a5  bench_v8_capacity.sh' | sha256sum -c -
export MTP_SWEEP_ID="final_$(date +%Y%m%d_%H%M%S_%N)"
OUT="$ROOT/bench_capacity/$MTP_SWEEP_ID"
mkdir "$OUT"
printf '%s\n' "$OUT" > bench_capacity/latest_final_dir.txt
printf '%s\n' "$MODE" > "$OUT/mode.txt"
RUN=""
SERVER_LOG=""
START_LINE=""
finish() {
    local rc=$?
    trap - EXIT
    if [[ -n "$SERVER_LOG" && -n "$START_LINE" && -f "$SERVER_LOG" ]]; then
        tail -n "+$((START_LINE+1))" "$SERVER_LOG" > "$OUT/final_server_delta.log" || true
    fi
    hy-smi > "$OUT/hy-smi-after.txt" 2>&1 || true
    printf 'exit_code=%s\n' "$rc" > "$OUT/status.txt"
    echo "FINAL_RESULT_DIR=$OUT"
    if (( rc != 0 )); then echo "STOP: inspect the raw evidence; do not change parameters."; fi
    exit "$rc"
}
trap finish EXIT
cp run_v8_final.sh verify_v8_final_text.py final_suite.sha256 "$OUT/"
sha256sum bench_v8_capacity.sh > "$OUT/benchmark_script.sha256"
RUN="$(cat runtime/latest_dir.txt)"
PID="$(cat "$RUN/server.pid")"
[[ "$PID" =~ ^[1-9][0-9]*$ ]]
kill -0 "$PID"
python3 - "$PID" "$RUN" "$ROOT" <<'PY'
import sys
from pathlib import Path
pid, run, root = sys.argv[1:]
p = Path("/proc")/pid
cmd = p.joinpath("cmdline").read_bytes().split(b"\0")
env = dict(x.split(b"=",1) for x in p.joinpath("environ").read_bytes().split(b"\0") if b"=" in x)
assert b"sglang.launch_server" in cmd
assert env.get(b"SENSENOVA_AB_RUN_ID") == run.encode()
assert env.get(b"PYTHONPATH") == (root+"/python").encode()
assert b"--enable-multimodal" not in cmd
assert env.get(b"SGLANG_KV_LAYOUT_HCU_FA") == b"0"
assert env.get(b"SGLANG_USE_HND_KVCACHE") == b"0"
print("VERIFIED_V8_TEXT_PID="+pid)
PY
SERVER_LOG="$RUN/server.log"
test -s "$SERVER_LOG"
START_LINE="$(wc -l < "$SERVER_LOG")"
printf '%s\n' "$RUN" > "$OUT/runtime_dir.txt"
hy-smi > "$OUT/hy-smi-before.txt"
curl -fsS --max-time 30 http://127.0.0.1:30000/health
cp "$RUN/launch_cmdline.txt" "$RUN/launch_meta.txt" "$RUN/library_config.sha256" "$OUT/"
python3 -u verify_v8_final_text.py --out "$OUT/text_probe" | tee "$OUT/text_probe.log"
if [[ "$MODE" == check ]]; then
    echo "V8_FINAL_TEXT_PROBE_DONE"
    exit 0
fi
for L in 128 512; do
    for C in 1 2 4 8 16 24 32; do
        echo "TEST: FINAL M100 BS32 $L/$L C$C"
        [[ "$(cat runtime/latest_dir.txt)" == "$RUN" ]]
        [[ "$(cat "$RUN/server.pid")" == "$PID" ]]
        bash bench_v8_capacity.sh v8_text "$L" "$L" "$C" 3 3 1 4 32 100
        echo "COMPLETED: FINAL $L/$L C$C"
    done
done
python3 - "$OUT" <<'PY'
from pathlib import Path
import csv, json, re, statistics, sys
root = Path(sys.argv[1])
rows = []
for p in root.glob("m100_g32_*/summary.json"):
    d = json.loads(p.read_text())
    l, c = d["input_len"], d["max_concurrency"]
    assert d["output_len"] == l and d["valid"] and d["clean_rounds"] == 3
    assert (p.parent/"status.txt").read_text().strip() == "EXIT_CODE=0"
    raw = [json.loads((p.parent/f"round_{i}.jsonl").read_text().splitlines()[-1]) for i in (1,2,3)]
    n = d["num_prompts"]
    for r in raw:
        assert r["completed"] == n and r["input_lens"] == [l]*n and r["output_lens"] == [l]*n
        assert not any(r["errors"])
        info = r["server_info"]
        assert info["max_mamba_cache_size"] == 100 and info["cuda_graph_max_bs_decode"] == 32
    log = (p.parent/"measurement_server.log").read_text()
    assert not re.search(r"Traceback|\bERROR\b|out of memory|compile after serving started",log,re.I)
    flags = re.findall(r"Decode batch,.*?cuda graph: (True|False)",log)
    rates = [r["output_throughput"] for r in raw]
    text = [r.get("generated_texts",[]) for r in raw]
    assert all(len(v)==n for v in text)
    rows.append(dict(input_len=l,output_len=l,concurrency=c,requests_per_round=n,
        output_throughput=d["median"]["output_throughput"],mean_ttft_ms=d["median"]["mean_ttft_ms"],
        mean_tpot_ms=d["median"]["mean_tpot_ms"],p95_tpot_ms=d["median"]["p95_tpot_ms"],
        mean_e2e_latency_ms=d["median"]["mean_e2e_latency_ms"],p95_e2e_latency_ms=d["median"]["p95_e2e_latency_ms"],
        accept_length=d["median"]["accept_length"],graph_true_samples=flags.count("True"),
        graph_false_samples=flags.count("False"),
        max_running_req_sample=max((int(v) for v in re.findall(r"Decode batch,.*?#running-req: (\d+)",log)),default=0),
        max_queue_req_sample=max((int(v) for v in re.findall(r"#queue-req: (\d+)",log)),default=0),
        retraction_log_matches=len(re.findall(r"^.*(?:retracted|retracting|retraction).*$",log,re.I|re.M)),
        throughput_range_pct=100*(max(rates)-min(rates))/statistics.median(rates),
        exact_text_r1_r2=sum(a==b for a,b in zip(text[0],text[1])),
        exact_text_r1_r3=sum(a==b for a,b in zip(text[0],text[2])),
        source_dir=str(p.parent)))
assert len(rows)==14
assert {(r["input_len"],r["concurrency"]) for r in rows} == {(l,c) for l in (128,512) for c in (1,2,4,8,16,24,32)}
rows.sort(key=lambda r:(r["input_len"],r["concurrency"]))
with (root/"comparison.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("FINAL_BENCHMARK_PASS=True")
print("NOTE: exact text differences are diagnostic, not a task accuracy score.")
PY
echo "V8_FINAL_BENCHMARK_DONE"
