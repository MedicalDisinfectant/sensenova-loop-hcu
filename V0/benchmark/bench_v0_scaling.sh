#!/usr/bin/env bash
set -eo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../scripts/common_env.sh"
require_model
require_source
ROOT="$RUN_DIR"
MODE=v0_text
IN="${1:-128}"
OUT="${2:-128}"
C="${3:-1}"
ROUNDS="${4:-3}"
SERVER_DIR="$RUN_DIR"
CLIENT_ROOT="$SGLANG_PYTHON_PATH"

for N in "$IN" "$OUT" "$C" "$ROUNDS"; do
    [[ "$N" =~ ^[1-9][0-9]*$ ]] || exit 2
done
(( IN + OUT <= CONTEXT_LENGTH && C <= 16 && ROUNDS <= 5 )) || exit 2
NREQ=$((2*C))
if (( NREQ < 4 )); then NREQ=4; fi
# Historical 128/64/C1 anchor uses one measured request per round.
if (( IN == 128 && OUT == 64 && C == 1 )); then NREQ=1; fi


export PYTHONPATH="$CLIENT_ROOT"

CLIENT="$PYTHONPATH/sglang/benchmark/serving.py"

test -s "$CLIENT"
RUN="$SERVER_DIR"
test -s "$RUN/server.pid"
SERVER_LOG="$RUN/server.log"

test -s "$SERVER_LOG"

D="$ROOT/bench_scaling/${MODE}_graph${GRAPH_MODE}_i${IN}_o${OUT}_c${C}_$(date +%Y%m%d_%H%M%S_%N)"

mkdir -p "$D"

echo "RESULT_DIR=$D"

curl -fsS --max-time 30 \
    "$BASE_URL/health"

curl -fsS --max-time 30 \
    "$BASE_URL/server_info" \
    > "$D/server_info_before.json"

"$PYTHON_BIN" - "$MODE" "$D/server_info_before.json" "$C" <<'PY'
import json
import sys
import os
from pathlib import Path

mode = sys.argv[1]
data = json.load(open(sys.argv[2]))

assert Path(data["model_path"]).resolve() == Path(os.environ["MODEL_PATH"]).resolve()
assert data["dtype"] == "bfloat16"
assert data["context_length"] == int(os.environ["CONTEXT_LENGTH"])
assert data["random_seed"] == int(os.environ["RANDOM_SEED"])
graph_on = os.environ["GRAPH_MODE"] == "on"
assert bool(data["disable_cuda_graph"]) == (not graph_on), ("Graph mode mismatch", data.get("disable_cuda_graph"))

expected_mm = mode.endswith("_mm")
actual_mm = data["enable_multimodal"] is True

assert actual_mm == expected_mm

assert data["speculative_algorithm"] is None

print("MODE:", mode)

for k in (
    "enable_multimodal",
    "speculative_algorithm",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
    "mem_fraction_static",
    "max_total_num_tokens",
    "cuda_graph_max_bs_decode",
):
    print(k, "=", data.get(k))

states = data.get("internal_states", [])
caps = [s["effective_max_running_requests_per_dp"] for s in states
        if isinstance(s.get("effective_max_running_requests_per_dp"), int)]
if caps:
    assert min(caps) >= int(sys.argv[3]), ("effective concurrency", caps)
    print("EFFECTIVE_MAX_RUNNING_REQUESTS:", min(caps))
else:
    assert isinstance(data.get("max_running_requests"), int)
    assert data["max_running_requests"] >= int(sys.argv[3])
    print("WARNING: effective capacity not exposed; check startup log. Configured:", data["max_running_requests"])
graph_bs = data.get("cuda_graph_max_bs_decode")
if graph_bs is None:
    graph_bs = data.get("cuda_graph_max_bs")
if graph_on:
    assert graph_bs == 4, ("Graph max batch size", graph_bs)
print("BENCH_CONFIG_PASS=True")
PY

PID="$(cat "$RUN/server.pid")"

kill -0 "$PID"

"$PYTHON_BIN" - "$PID" "$RUN" "$MODE" "$ROOT" <<'PY'
import sys
import os
from pathlib import Path
pid, run, mode, root = sys.argv[1:]
env = dict(x.split(b"=", 1) for x in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in x)
cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
assert b"sglang.launch_server" in cmd
expected = Path(os.environ["SGLANG_PYTHON_PATH"]).resolve()
paths = env.get(b"PYTHONPATH", b"").decode().split(":")
assert paths and Path(paths[0]).resolve() == expected, ("Unexpected V0 source", paths, str(expected))
assert env.get(b"SGLANG_KV_LAYOUT_HCU_FA") == b"0"
assert env.get(b"SGLANG_USE_HND_KVCACHE") == b"0"
for name in (b"ROCBLAS_TENSILE_LIBPATH", b"ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH"):
    assert not env.get(name), ("Unexpected matrix library override", name, env.get(name))
for name in ("SENSENOVA_FUSED_SINKHORN", "SENSENOVA_FUSED_BMM",
             "SENSENOVA_FUSED_ROUTER_LINEAR", "SENSENOVA_V5_ROUTER_NORM",
             "SENSENOVA_V6_MHC_MERGE", "SENSENOVA_V7_MHC_FRONT"):
    assert env.get(name.encode()) in (None, b"0"), ("Unexpected V0 fusion", name)
assert env.get(b"SENSENOVA_V8_GATEUP_BS1") in (None, b"0")
print("V0_SOURCE_AND_ENV_PASS=True")
PY

echo '0d65ec5e4490eaf5bc999cd11f045688b05ff6a040b6fabc4e5e60faf134e574  '"$CLIENT" | sha256sum -c -

tr '\0' '\n' < "/proc/$PID/environ" |
    grep -E '^(PYTHONPATH|ROCBLAS_TENSILE_LIBPATH|SGLANG_KV_LAYOUT_HCU_FA|SGLANG_USE_HND_KVCACHE|SENSENOVA_.*)=' \
    > "$D/server_env.txt"

cp "$RUN/launch_cmdline.txt" "$D/" 2>/dev/null || true
cp "$RUN/launch_meta.txt" "$D/" 2>/dev/null || true
cp "$RUN/library_config.sha256" "$D/" 2>/dev/null || true

sha256sum "$CLIENT" > "$D/benchmark_client.sha256"
cp "$SERVER_LOG" "$D/server_startup_snapshot.log"
V0_SRC="$SGLANG_PYTHON_PATH"
sha256sum "$V0_SRC/sglang/srt/models/sensenova_loop.py" > "$D/v0_model_source.sha256"


if command -v hy-smi >/dev/null; then hy-smi > "$D/hy-smi-before.txt" || true; fi

START_LINE="$(wc -l < "$SERVER_LOG")"

finish() {
    RC=$?
    set +e

    tail -n "+$((START_LINE+1))" "$SERVER_LOG" \
        > "$D/server_delta.log"

    if command -v hy-smi >/dev/null; then hy-smi > "$D/hy-smi-after.txt" || true; fi

    curl -fsS --max-time 30 \
        "$BASE_URL/server_info" \
        > "$D/server_info_after.json"

    echo "EXIT_CODE=$RC" > "$D/status.txt"
    echo "RESULT_DIR=$D"

    trap - EXIT
    exit "$RC"
}

trap finish EXIT

ARGS=(
    --backend sglang
    --host 127.0.0.1
    --port "$PORT"
    --model "$MODEL_PATH"
    --tokenizer "$MODEL_PATH"

    --dataset-name random-ids
    --tokenize-prompt
    --random-input-len "$IN"
    --random-output-len "$OUT"
    --random-range-ratio 1

    --num-prompts "$NREQ"
    --max-concurrency "$C"
    --request-rate inf
    --warmup-requests 1
    --flush-cache

    --temperature 0
    --seed "$RANDOM_SEED"
    --output-details
    --disable-tqdm
)

# A full untimed benchmark invocation warms the requested batch shape.
if (( NREQ != 1 )); then
    echo "========== SHAPE WARMUP =========="
    "$PYTHON_BIN" -u -m sglang.benchmark.serving "${ARGS[@]}" \
        --output-file "$D/shape_warmup.jsonl" 2>&1 | tee "$D/shape_warmup.log"
fi

WARM_END="$(wc -l < "$SERVER_LOG")"
tail -n "+$((START_LINE+1))" "$SERVER_LOG" > "$D/warmup_server.log"

for ((I=1; I<=ROUNDS; I++)); do
    ROUND_START="$(wc -l < "$SERVER_LOG")"
    echo "========== $MODE ROUND $I =========="

    "$PYTHON_BIN" -u -m sglang.benchmark.serving \
        "${ARGS[@]}" \
        --output-file "$D/round_$I.jsonl" \
        2>&1 | tee "$D/round_$I.log"
    tail -n "+$((ROUND_START+1))" "$SERVER_LOG" > "$D/round_${I}_server.log"
done

tail -n "+$((WARM_END+1))" "$SERVER_LOG" > "$D/measurement_server.log"

"$PYTHON_BIN" - "$D" "$MODE" "$IN" "$OUT" "$C" "$NREQ" "$ROUNDS" <<'PY' | tee "$D/summary.txt"
import json
import sys
import statistics
import re
from pathlib import Path

root = Path(sys.argv[1])
mode = sys.argv[2]
ni, no, c, nreq, rounds = map(int, sys.argv[3:])

keys = [
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "mean_e2e_latency_ms",
    "output_throughput",
    "accept_length",
    "p95_ttft_ms", "p95_tpot_ms", "p95_e2e_latency_ms",
    "request_throughput", "max_concurrent_requests",
]

rows = []

for i in range(1, rounds + 1):
    path = root / f"round_{i}.jsonl"

    data = json.loads(path.read_text().splitlines()[-1])

    assert data["completed"] == nreq, data["completed"]
    assert data["input_lens"] == [ni] * nreq
    assert data["output_lens"] == [no] * nreq
    assert data.get("total_input_vision_tokens", 0) == 0
    assert data["max_concurrency"] == c
    log = (root / f"round_{i}_server.log").read_text()
    if re.search(r"compile after serving started|Traceback|\bERROR\b", log):
        # Preserve the observation but do not silently include it in a clean median.
        print("WARNING: runtime compile/error in round", i)
    row_log_clean = not bool(re.search(r"compile after serving started|Traceback|\bERROR\b", log))

    row = {
        "round": i,
        "log_clean": row_log_clean,
        **{k: data.get(k) for k in keys},
    }

    rows.append(row)

    print(json.dumps(row, ensure_ascii=False))

summary = {}

for key in keys:
    values = [
        r[key] for r in rows
        if r["log_clean"] and isinstance(r[key], (int, float))
    ]

    summary[key] = (
        statistics.median(values)
        if values else None
    )

result = {
    "rounds": rows,
    "graph_mode": __import__("os").environ["GRAPH_MODE"],
    "median": summary,
    "mode": mode, "input_len": ni, "output_len": no,
    "max_concurrency": c, "num_prompts": nreq,
    "clean_rounds": sum(r["log_clean"] for r in rows),
    "valid": all(r["log_clean"] for r in rows),
}

(root / "summary.json").write_text(
    json.dumps(result, indent=2)
)

print("========== CLEAN ROUND MEDIAN ==========")
print(json.dumps(summary, indent=2))
print("BENCHMARK_PASS=" + str(result["valid"]))
raise SystemExit(0 if result["valid"] else 1)
PY

