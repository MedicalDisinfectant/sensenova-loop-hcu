#!/usr/bin/env bash
# Source this file from any V0 shell entry point.
V0_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -f "$V0_ROOT/config/env.local.sh" ]]; then
    source "$V0_ROOT/config/env.local.sh"
fi
# DTK is an external runtime, not part of the repository.
if [[ -n "${DTK_ENV:-}" ]]; then
    test -r "$DTK_ENV" || { echo "DTK_ENV is not readable: $DTK_ENV" >&2; exit 2; }
    # Vendor setup scripts may refer to unset variables.
    _v0_nounset=0
    [[ $- == *u* ]] && _v0_nounset=1
    set +u
    source "$DTK_ENV"
    if (( _v0_nounset )); then set -u; fi
elif [[ -r /opt/dtk/env.sh ]]; then
    _v0_nounset=0
    [[ $- == *u* ]] && _v0_nounset=1
    set +u
    source /opt/dtk/env.sh
    if (( _v0_nounset )); then set -u; fi
fi
export PYTHON_BIN="${PYTHON_BIN:-python3}"
export SGLANG_PYTHON_PATH="${SGLANG_PYTHON_PATH:-$V0_ROOT/source/python}"
export RUN_DIR="${RUN_DIR:-$V0_ROOT/runtime}"
export GPU_ID="${GPU_ID:-${HIP_VISIBLE_DEVICES:-0}}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-30000}"
export GRAPH_MODE="${GRAPH_MODE:-off}"
export CONTEXT_LENGTH="${CONTEXT_LENGTH:-2048}"
export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
export RANDOM_SEED="${RANDOM_SEED:-20261127}"
export MODEL_PATH="${MODEL_PATH:-${SENSENOVA_MODEL:-}}"
# Normalize paths before any launcher changes directory.
export SGLANG_PYTHON_PATH="$(realpath -m -- "$SGLANG_PYTHON_PATH")"
export RUN_DIR="$(realpath -m -- "$RUN_DIR")"
if [[ -n "$MODEL_PATH" ]]; then export MODEL_PATH="$(realpath -m -- "$MODEL_PATH")"; fi
export BASE_URL="${BASE_URL:-http://127.0.0.1:$PORT}"
export HIP_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$SGLANG_PYTHON_PATH"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export no_proxy=127.0.0.1,localhost,::1
export NO_PROXY="$no_proxy"
export SGLANG_KV_LAYOUT_HCU_FA=0 SGLANG_USE_HND_KVCACHE=0
unset HIP_LAUNCH_BLOCKING CUDA_LAUNCH_BLOCKING AMD_SERIALIZE_KERNEL
unset SENSENOVA_LAYER3_DIAG SENSENOVA_LAYER3_KV_AUDIT
unset SENSENOVA_STAGE12_REF SENSENOVA_STAGE12_AUDIT
unset SENSENOVA_SPLIT_PHASE_DIAG SENSENOVA_L3_REAL_CAPTURE
unset SENSENOVA_CAPTURE_INVALID_KV_INDICES SENSENOVA_L3_CAPTURE_DIR
unset SENSENOVA_TRACE_PREFILL SENSENOVA_TRACE_DECODE
unset SENSENOVA_DEBUG_BYPASS_MHC SENSENOVA_GDN_TORCH_FALLBACK
unset SENSENOVA_FUSED_SINKHORN SENSENOVA_FUSED_BMM SENSENOVA_FUSED_ROUTER_LINEAR
unset SENSENOVA_V5_ROUTER_NORM SENSENOVA_V6_MHC_MERGE SENSENOVA_V7_MHC_FRONT SENSENOVA_V8_GATEUP_BS1
unset ROCBLAS_TENSILE_LIBPATH ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH ROCBLAS_LAYER ROCBLAS_LOG_BENCH_PATH
# Python HTTP server, no optional Rust/gRPC server.
export SGLANG_RUST_SERVER=0 SGLANG_RUST_BUILD_MODE=never
unset SGLANG_GRPC_PORT
require_model() {
    [[ -n "$MODEL_PATH" && -f "$MODEL_PATH/config.json" ]] || {
        echo "Set MODEL_PATH to the local model directory containing config.json." >&2; exit 2;
    }
}
require_source() {
    test -f "$SGLANG_PYTHON_PATH/sglang/srt/models/sensenova_loop.py"
    test -f "$SGLANG_PYTHON_PATH/sglang/srt/configs/sensenova_loop.py"
    test -f "$SGLANG_PYTHON_PATH/sglang/srt/mem_cache/memory_pool.py"
}
