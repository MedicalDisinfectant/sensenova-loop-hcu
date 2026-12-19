#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
V6="$ROOT/V6"
V7="$ROOT/V7"
SRC="$V6/runtime/python"

OUT="$V7/runtime/capture/$(date +%Y%m%d_%H%M%S_%N)"

mkdir -p "$OUT"

# 继承 V6 全部融合优化和运行环境
set +u
source "${DTK_ROOT:-/opt/dtk}/env.sh"
set -u
source "$V6/scripts/ab_env.sh"

export PYTHONPATH="$SRC"
export SENSENOVA_V7_MHC_FRONT=1

# 禁止使用历史 tuned rocBLAS
unset ROCBLAS_TENSILE_LIBPATH

# 关闭 Host Staging Buffer 相关环境变量
while IFS= read -r name; do
    unset "$name"
done < <(
    compgen -e | grep '^SGLANG_DISAGG_HOST_STAGING_BUFFER' || true
)

# 必须在 common_env.sh 之后开启日志
export ROCBLAS_LAYER=3
export ROCBLAS_LOG_BENCH_PATH="$OUT/bench.log"
export ROCBLAS_LOG_TRACE_PATH="$OUT/trace.log"

python3 "$V6/validation/check_sources.py" v6 --resolve \
    | tee "$OUT/source_check.txt"

env | grep -E '^(SENSENOVA_|ROCBLAS_|HIP_VISIBLE_DEVICES|PYTHONPATH|SGLANG_KV_LAYOUT|SGLANG_USE_HND)' \
    | sort > "$OUT/capture_env.txt"

printf '%s\n' "$OUT" > "$V7/runtime/latest_capture_dir.txt"

ARGS=(
    --model-path "${MODEL_PATH:-/SenseNova-Loop-9B}"
    --trust-remote-code
    --model-impl sglang
    --dtype bfloat16
    --tp-size 1
    --pp-size 1
    --attention-backend triton
    --linear-attn-backend triton
    --context-length 2048
    --max-running-requests 64
    --stream-interval 1
    --cuda-graph-max-bs 4
    --random-seed 20261127
    --host 127.0.0.1
    --port 30000
)

printf '%q ' python3 -u -m sglang.launch_server \
    "${ARGS[@]}" > "$OUT/launch_cmdline.txt"

echo >> "$OUT/launch_cmdline.txt"

echo "CAPTURE_DIR=$OUT"
echo "BENCH_LOG=$ROCBLAS_LOG_BENCH_PATH"
echo "TRACE_LOG=$ROCBLAS_LOG_TRACE_PATH"

cd "$SRC"

exec python3 -u -m sglang.launch_server \
    "${ARGS[@]}" > "$OUT/rocmblas.txt" 2>&1
