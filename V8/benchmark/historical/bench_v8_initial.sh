#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$(realpath "$0")")"

ROOT="$PWD"
MODE="${1:-}"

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

D="$ROOT/bench/${MODE}_$(date +%Y%m%d_%H%M%S_%N)"

mkdir -p "$D"

echo "RESULT_DIR=$D"

curl -fsS --max-time 30 \
    http://127.0.0.1:30000/health

curl -fsS --max-time 30 \
    http://127.0.0.1:30000/server_info \
    > "$D/server_info_before.json"

python3 - "$MODE" "$D/server_info_before.json" <<'PY'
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
    assert data["speculative_num_steps"] == 2
    assert data["speculative_eagle_topk"] == 1
    assert data["speculative_num_draft_tokens"] == 3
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

print("BENCH_CONFIG_PASS=True")
PY

PID="$(cat "$RUN/server.pid")"

kill -0 "$PID"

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
    --random-input-len 128
    --random-output-len 64
    --random-range-ratio 1

    --num-prompts 1
    --max-concurrency 1
    --request-rate inf
    --warmup-requests 1
    --flush-cache

    --temperature 0
    --seed 20261127
    --output-details
    --disable-tqdm
)

for I in 1 2 3; do
    echo "========== $MODE ROUND $I =========="

    python3 -u -m sglang.benchmark.serving \
        "${ARGS[@]}" \
        --output-file "$D/round_$I.jsonl" \
        2>&1 | tee "$D/round_$I.log"
done

python3 - "$D" <<'PY' | tee "$D/summary.txt"
import json
import sys
import statistics
from pathlib import Path

root = Path(sys.argv[1])

keys = [
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "mean_e2e_latency_ms",
    "output_throughput",
    "accept_length",
]

rows = []

for i in range(1, 4):
    path = root / f"round_{i}.jsonl"

    data = json.loads(path.read_text().splitlines()[-1])

    assert data["completed"] == 1
    assert data["input_lens"] == [128]
    assert data["output_lens"] == [64]

    row = {
        "round": i,
        **{k: data.get(k) for k in keys},
    }

    rows.append(row)

    print(json.dumps(row, ensure_ascii=False))

summary = {}

for key in keys:
    values = [
        r[key] for r in rows
        if isinstance(r[key], (int, float))
    ]

    summary[key] = (
        statistics.median(values)
        if values else None
    )

result = {
    "rounds": rows,
    "median": summary,
    "valid": True,
}

(root / "summary.json").write_text(
    json.dumps(result, indent=2)
)

print("========== THREE ROUND MEDIAN ==========")
print(json.dumps(summary, indent=2))
print("BENCHMARK_PASS=True")
PY

