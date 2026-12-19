#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$(realpath "$0")")"

ROOT="$PWD"
MODE="${1:-}"
IN="${2:-128}"
OUT="${3:-128}"
C="${4:-1}"
ROUNDS="${5:-3}"
STEPS="${6:?Expected MTP steps}"
TOPK="${7:?Expected MTP topk}"
DRAFT_TOKENS="${8:?Expected MTP draft tokens}"
GRAPH_BS="${9:?Expected Graph BS}"
MAMBA_CACHE="${10:?Expected Mamba cache slots}"
[[ "$MAMBA_CACHE" == 100 ]] || exit 2
[[ "$STEPS/$TOPK/$DRAFT_TOKENS" == "3/1/4" ]] || exit 2
[[ "$GRAPH_BS" == 16 || "$GRAPH_BS" == 32 ]] || exit 2
[[ "$MODE" == "v8_text" ]] || exit 2
for N in "$STEPS" "$TOPK" "$DRAFT_TOKENS"; do
    [[ "$N" =~ ^[1-9][0-9]*$ ]] || exit 2
done
SWEEP_ID="${MTP_SWEEP_ID:-manual}"
[[ "$SWEEP_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2

for N in "$IN" "$OUT" "$C" "$ROUNDS"; do
    [[ "$N" =~ ^[1-9][0-9]*$ ]] || exit 2
done
(( IN + OUT <= 2048 && C <= 32 && ROUNDS <= 5 )) || exit 2
NREQ=$((2*C))
if (( NREQ < 4 )); then NREQ=4; fi


case "$MODE" in
    v7_text)
        PTR="../V7/runtime/v7/latest_dir.txt"
        ;;
    v7_mm)
        PTR="../V7/runtime/v7_mm/latest_dir.txt"
        ;;
    v8_text)
        PTR="runtime/latest_dir.txt"
        ;;
    v8_mm)
        PTR="runtime_mm/latest_dir.txt"
        ;;
    *)
        echo "Usage: $0 {v7_text|v7_mm|v8_text|v8_mm}"
        exit 2
        ;;
esac

source /opt/dtk/env.sh

export PYTHONPATH="$ROOT/python"

CLIENT="$PYTHONPATH/sglang/benchmark/serving.py"

test -s "$CLIENT"
test -s "$PTR"

RUN="$(cat "$PTR")"
SERVER_LOG="$RUN/server.log"

test -s "$SERVER_LOG"

D="$ROOT/bench_capacity/$SWEEP_ID/m${MAMBA_CACHE}_g${GRAPH_BS}_s${STEPS}_k${TOPK}_d${DRAFT_TOKENS}_i${IN}_o${OUT}_c${C}_$(date +%Y%m%d_%H%M%S_%N)"

mkdir -p "$D"

echo "RESULT_DIR=$D"

curl -fsS --max-time 30 \
    http://127.0.0.1:30000/health

curl -fsS --max-time 30 \
    http://127.0.0.1:30000/server_info \
    > "$D/server_info_before.json"

python3 - "$MODE" "$D/server_info_before.json" "$C" "$STEPS" "$TOPK" "$DRAFT_TOKENS" "$GRAPH_BS" "$MAMBA_CACHE" <<'PY'
import json
import sys

mode = sys.argv[1]
data = json.load(open(sys.argv[2]))

assert data["model_path"] == "/SenseNova-Loop-9B"
assert data["dtype"] == "bfloat16"
assert data["context_length"] == 2048
assert data["random_seed"] == 20261127
assert not data["disable_cuda_graph"]

expected_mm = mode.endswith("_mm")
actual_mm = data["enable_multimodal"] is True

assert actual_mm == expected_mm

if mode.startswith("v8"):
    assert data["speculative_algorithm"] in ("NEXTN", "EAGLE")
    for key, expected in zip(
        ("speculative_num_steps", "speculative_eagle_topk",
         "speculative_num_draft_tokens"), map(int, sys.argv[4:7])
    ):
        assert data[key] == expected, (key, data[key], expected)
    assert abs(data["mem_fraction_static"] - 0.803) < 1e-8, (
        "mem_fraction_static differs from historical baseline", data["mem_fraction_static"])
    assert data["max_running_requests"] == 64
    assert data["tp_size"] == data["pp_size"] == 1
    assert data["attention_backend"] == data["linear_attn_backend"] == "triton"
    assert data["speculative_draft_model_path"] == "/root/private_data/sensenova_mtp_assets"
else:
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
assert caps and min(caps) >= int(sys.argv[3]), ("effective concurrency", caps)
assert min(caps) >= 32, ("capacity target not met", caps)
expected_cache = int(sys.argv[8])
assert data["max_mamba_cache_size"] == expected_cache
assert all(s["max_mamba_cache_size"] == expected_cache for s in states)
assert data["mamba_ssm_dtype"] is None, "state dtype override changed"
assert abs(data["mamba_full_memory_ratio"] - 0.9) < 1e-8
assert data["max_total_num_tokens"] >= 100000, "KV capacity safety floor"
print("MAMBA_CACHE_SLOTS:", expected_cache)
print("EFFECTIVE_MAX_RUNNING_REQUESTS:", min(caps))
expected_graph = int(sys.argv[7])
assert data["cuda_graph_max_bs_decode"] == expected_graph
decode = data["cuda_graph_config"]["decode"]
assert decode["backend"] == "full", decode
assert decode["max_bs"] == expected_graph, decode
assert expected_graph in decode["bs"], decode
assert not data.get("disable_decode_cuda_graph"), data
print("GRAPH_CONFIG:", decode)
print("BENCH_CONFIG_PASS=True")
PY

PID="$(cat "$RUN/server.pid")"

kill -0 "$PID"

python3 - "$PID" "$RUN" "$MODE" "$ROOT" <<'PY'
import sys
from pathlib import Path
pid, run, mode, root = sys.argv[1:]
env = dict(x.split(b"=", 1) for x in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in x)
cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
assert b"sglang.launch_server" in cmd
assert env.get(b"SENSENOVA_AB_RUN_ID") == run.encode()
expected = Path(root) / "python" if mode.startswith("v8") else Path(root).parent / "V6/python"
assert env.get(b"PYTHONPATH") == str(expected).encode()
assert env.get(b"SGLANG_KV_LAYOUT_HCU_FA") == b"0"
assert env.get(b"SGLANG_USE_HND_KVCACHE") == b"0"
assert env.get(b"SENSENOVA_V8_GATEUP_BS1") == b"0"
for name in ("SENSENOVA_FUSED_SINKHORN", "SENSENOVA_FUSED_BMM",
             "SENSENOVA_FUSED_ROUTER_LINEAR", "SENSENOVA_V5_ROUTER_NORM",
             "SENSENOVA_V6_MHC_MERGE", "SENSENOVA_V7_MHC_FRONT"):
    assert env.get(name.encode()) == b"1", name
PY

echo '0d65ec5e4490eaf5bc999cd11f045688b05ff6a040b6fabc4e5e60faf134e574  '"$CLIENT" | sha256sum -c -

tr '\0' '\n' < "/proc/$PID/environ" |
    grep -E '^(PYTHONPATH|ROCBLAS_TENSILE_LIBPATH|SGLANG_KV_LAYOUT_HCU_FA|SGLANG_USE_HND_KVCACHE|SENSENOVA_.*)=' \
    > "$D/server_env.txt"

cp "$RUN/launch_cmdline.txt" "$D/" 2>/dev/null || true
cp "$RUN/launch_meta.txt" "$D/" 2>/dev/null || true
cp "$RUN/library_config.sha256" "$D/" 2>/dev/null || true

sha256sum "$CLIENT" > "$D/benchmark_client.sha256"

if [[ -f ../V2/python/sglang/benchmark/serving.py ]]; then
    sha256sum ../V2/python/sglang/benchmark/serving.py \
        > "$D/historical_benchmark_client.sha256"
fi

hy-smi > "$D/hy-smi-before.txt"

START_LINE="$(wc -l < "$SERVER_LOG")"

finish() {
    RC=$?
    set +e

    tail -n "+$((START_LINE+1))" "$SERVER_LOG" \
        > "$D/server_delta.log"

    hy-smi > "$D/hy-smi-after.txt"

    curl -fsS --max-time 30 \
        http://127.0.0.1:30000/server_info \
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
    --port 30000
    --model /SenseNova-Loop-9B
    --tokenizer /SenseNova-Loop-9B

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
    --seed 20261127
    --output-details
    --disable-tqdm
)

# A full untimed benchmark invocation warms the requested batch shape.
echo "========== SHAPE WARMUP =========="
python3 -u -m sglang.benchmark.serving "${ARGS[@]}" \
    --output-file "$D/shape_warmup.jsonl" 2>&1 | tee "$D/shape_warmup.log"

WARM_END="$(wc -l < "$SERVER_LOG")"
tail -n "+$((START_LINE+1))" "$SERVER_LOG" > "$D/warmup_server.log"

for ((I=1; I<=ROUNDS; I++)); do
    ROUND_START="$(wc -l < "$SERVER_LOG")"
    echo "========== $MODE ROUND $I =========="

    python3 -u -m sglang.benchmark.serving \
        "${ARGS[@]}" \
        --output-file "$D/round_$I.jsonl" \
        2>&1 | tee "$D/round_$I.log"
    tail -n "+$((ROUND_START+1))" "$SERVER_LOG" > "$D/round_${I}_server.log"
done

tail -n "+$((WARM_END+1))" "$SERVER_LOG" > "$D/measurement_server.log"

python3 - "$D" "$MODE" "$IN" "$OUT" "$C" "$NREQ" "$ROUNDS" <<'PY' | tee "$D/summary.txt"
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
    assert data["total_input_vision_tokens"] == 0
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
    "median": summary,
    "mtp_config": {
        k: json.loads((root / "server_info_before.json").read_text())[k]
        for k in ("speculative_num_steps", "speculative_eagle_topk",
                  "speculative_num_draft_tokens", "mem_fraction_static",
                  "max_total_num_tokens", "cuda_graph_max_bs_decode")
    },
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

