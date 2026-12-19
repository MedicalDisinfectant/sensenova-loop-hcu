#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(realpath "$0")")"

HOME_V8="$PWD"
HOME_V7="$(realpath ../V7)"
HOME_V6="$(realpath ../V6)"
SRC="$HOME_V8/python"
DRAFT="/root/private_data/sensenova_mtp_assets"

STEPS="${1:-2}"
TOPK="${2:-1}"
DRAFT_TOKENS="${3:-3}"
GRAPH_BS="${4:?Expected Graph BS (16 or 32)}"
MAMBA_CACHE="${5:?Expected Mamba cache slots}"
[[ "$MAMBA_CACHE" == 100 ]] || exit 2
[[ "$STEPS/$TOPK/$DRAFT_TOKENS" == "3/1/4" ]] || exit 2
[[ "$GRAPH_BS" == 16 || "$GRAPH_BS" == 32 ]] || exit 2

set +u
source /opt/dtk/env.sh
set -u

source "$HOME_V6/common_env.sh"

unset ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH
unset ROCBLAS_LAYER
unset ROCBLAS_LOG_BENCH_PATH
unset ROCBLAS_LOG_TRACE_PATH

export SPT_NOENV=1

sha256sum -c \
    "$HOME_V7/verified_original_library.sha256" \
    > /dev/null

export ROCBLAS_TENSILE_LIBPATH="$(cat \
    "$HOME_V7/verified_tuned_library_path.txt")"

test -d "$ROCBLAS_TENSILE_LIBPATH"

sha256sum -c \
    "$HOME_V7/verified_tuned_library.sha256" \
    > /dev/null

export PYTHONPATH="$SRC"

export SENSENOVA_FUSED_SINKHORN=1
export SENSENOVA_FUSED_BMM=1
export SENSENOVA_FUSED_ROUTER_LINEAR=1
export SENSENOVA_V5_ROUTER_NORM=1
export SENSENOVA_V6_MHC_MERGE=1
export SENSENOVA_V7_MHC_FRONT=1

export SENSENOVA_V8_GATEUP_BS1=0
export SENSENOVA_V8_GATEUP_BS1_DEBUG=0

export SENSENOVA_V3_BMM_DEBUG=0
export SENSENOVA_V4_ROUTER_DEBUG=0
export SENSENOVA_V5_ROUTER_NORM_DEBUG=0
export SENSENOVA_V6_MHC_MERGE_DEBUG=0
export SENSENOVA_V7_MHC_FRONT_DEBUG=0

echo "========== V8 SOURCE CHECK =========="

(
    cd "$SRC"

    python3 - <<'PY'
import importlib.util
import hashlib
import os
from pathlib import Path

root = Path(os.environ["PYTHONPATH"]).resolve()

for name, expected_sha in [
    (
        "sglang.srt.configs.model_config",
        "145244816d3e5a18cd8800fcc2c15de57b27e8f218f78863ca4d3c47a47be4c3"
    ),
    (
        "sglang.srt.models.qwen3_5_mtp",
        "86f18bdbd2cbab7fd891fbff1af547d7615a80435f31e776e6262f40dc52d645"
    ),
]:
    spec = importlib.util.find_spec(name)
    assert spec and spec.origin, name

    path = Path(spec.origin).resolve()
    assert path.is_relative_to(root), path

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == expected_sha, (name, sha)

    print("SOURCE_OK:", path)

print("V8_SOURCE_RESOLUTION_PASS=True")
PY
)

echo "========== MTP ASSETS CHECK =========="

test -s "$DRAFT/config.json"
test -s "$DRAFT/modeling_sensenova_loop.py"

(
    cd "$DRAFT"

    echo 'b6f4803c254e4bad7282ec5e288e6e542bb72f9ecc7c1e429dfe636d858f2fdf  mtp.safetensors' \
        | sha256sum -c -
)

echo "========== PORT CHECK =========="

python3 - <<'PY'
import socket

with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 30000))

print("PORT_30000_FREE=True")
PY

mkdir -p "$HOME_V8/runtime"

PTR="$HOME_V8/runtime/latest_dir.txt"

if [[ -f "$PTR" ]]; then
    OLD="$(cat "$PTR")"

    if [[ -f "$OLD/server.pid" ]] &&
       kill -0 "$(cat "$OLD/server.pid")" 2>/dev/null; then
        echo "STOP: previous V8 PID is still alive"
        exit 1
    fi
fi

D="$HOME_V8/runtime/$(date +%Y%m%d_%H%M%S_%N)"

mkdir "$D"

export SENSENOVA_AB_RUN_ID="$D"

printf '%s\n' "$D" > "$PTR"

find "$ROCBLAS_TENSILE_LIBPATH" -type f -print0 |
    sort -z |
    xargs -0 sha256sum > "$D/library_config.sha256"

printf '%s\n' \
    "version=v8" \
    "debug=0" \
    "random_seed=20261127" \
    "speculative_algorithm=NEXTN" \
    "speculative_num_steps=$STEPS" \
    "speculative_eagle_topk=$TOPK" \
    "speculative_num_draft_tokens=$DRAFT_TOKENS" \
    "cuda_graph_max_bs=$GRAPH_BS" \
    "mem_fraction_static=0.803" \
    "max_mamba_cache_size=$MAMBA_CACHE" \
    > "$D/launch_meta.txt"

ARGS=(
    --model-path /SenseNova-Loop-9B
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
    --cuda-graph-max-bs "$GRAPH_BS"
    --mem-fraction-static 0.803
    --max-mamba-cache-size "$MAMBA_CACHE"
    --random-seed 20261127
    --host 127.0.0.1
    --port 30000

    --speculative-algorithm NEXTN
    --speculative-draft-model-path "$DRAFT"
    --speculative-num-steps "$STEPS"
    --speculative-eagle-topk "$TOPK"
    --speculative-num-draft-tokens "$DRAFT_TOKENS"
)

printf '%q ' python3 -u -m sglang.launch_server \
    "${ARGS[@]}" > "$D/launch_cmdline.txt"

printf '\n' >> "$D/launch_cmdline.txt"

cd "$SRC"

nohup setsid python3 -u -m sglang.launch_server \
    "${ARGS[@]}" \
    > "$D/server.log" 2>&1 < /dev/null &

echo $! > "$D/server.pid"

echo "STARTED V8 PID=$(cat "$D/server.pid")"
echo "RUN_DIR=$D"
echo "MTP: NEXTN steps=$STEPS topk=$TOPK draft_tokens=$DRAFT_TOKENS"
echo "tail -f '$D/server.log'"
