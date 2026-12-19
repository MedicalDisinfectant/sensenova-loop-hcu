#!/usr/bin/env bash
set -euo pipefail
: "${V8_FRAMEWORK:?}" "${V8_MODEL:?}" "${V8_DRAFT:?}" "${ROCBLAS_TENSILE_LIBPATH:?}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
python3 "$ROOT/validation/check_sources.py"
(cd "$V8_DRAFT"; echo 'b6f4803c254e4bad7282ec5e288e6e542bb72f9ecc7c1e429dfe636d858f2fdf  mtp.safetensors' | sha256sum -c -)
# Overlay must be installed into a dedicated compatible framework checkout first.
(cd "$V8_FRAMEWORK"; sha256sum -c "$ROOT/source/SHA256SUMS.txt")
export PYTHONPATH="$V8_FRAMEWORK"
export SPT_NOENV=1 SENSENOVA_FUSED_SINKHORN=1 SENSENOVA_FUSED_BMM=1 SENSENOVA_FUSED_ROUTER_LINEAR=1 SENSENOVA_V5_ROUTER_NORM=1 SENSENOVA_V6_MHC_MERGE=1 SENSENOVA_V7_MHC_FRONT=1 SENSENOVA_V8_GATEUP_BS1=0 SENSENOVA_V8_GATEUP_BS1_DEBUG=0
unset ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH ROCBLAS_LAYER ROCBLAS_LOG_BENCH_PATH ROCBLAS_LOG_TRACE_PATH
cd "$V8_FRAMEWORK"
exec python3 -u -m sglang.launch_server --model-path "$V8_MODEL" --trust-remote-code --model-impl sglang --dtype bfloat16 --tp-size 1 --pp-size 1 --attention-backend triton --linear-attn-backend triton --context-length 2048 --max-running-requests 64 --stream-interval 1 --cuda-graph-max-bs 32 --mem-fraction-static 0.803 --max-mamba-cache-size 100 --random-seed 20261127 --host 127.0.0.1 --port 30000 --speculative-algorithm NEXTN --speculative-draft-model-path "$V8_DRAFT" --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
