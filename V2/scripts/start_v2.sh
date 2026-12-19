#!/usr/bin/env bash
# V2: SenseNova-Loop-9B, BF16, TP1, NHD, Triton, Graph ON (BS4), Sinkhorn + two-stream BMM.
set -euo pipefail

source "$(dirname "$0")/common_env.sh"
bash "$HERE/scripts/verify.sh"
[[ "$MODEL" = /* && -d "$MODEL" ]] || { echo "Set MODEL_PATH to an absolute model directory"; exit 1; }

mkdir -p "$V2"
MODEL_FILE="$SRC/sglang/srt/models/sensenova_loop.py"
if [ ! -s "$MODEL_FILE" ] || ! grep -q 'fused_sinkhorn_2stream' "$MODEL_FILE" || ! grep -q 'SENSENOVA_FUSED_SINKHORN' "$MODEL_FILE"; then
    echo "V2_SOURCE_MISSING_OR_NOT_FUSED: $MODEL_FILE"
    exit 1
fi
cd "$SRC"

# Do not start another server over an existing one.
if [ -s "$V2/server.pid" ] && kill -0 "$(cat "$V2/server.pid")" 2>/dev/null; then
    echo "Server PID is still running: $(cat "$V2/server.pid")"
    echo "Check it before starting another server."
    exit 1
fi

python3 - <<'PY'
import socket
with socket.socket() as s:
    s.settimeout(1)
    if s.connect_ex(("127.0.0.1", 30000)) == 0:
        raise SystemExit("Port 30000 is occupied; stop the existing server first.")
PY

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export no_proxy=127.0.0.1,localhost,::1
export NO_PROXY="$no_proxy"
export PYTHONPATH="$SRC"
export HIP_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

export SGLANG_KV_LAYOUT_HCU_FA=0
export SGLANG_USE_HND_KVCACHE=0

unset HIP_LAUNCH_BLOCKING CUDA_LAUNCH_BLOCKING AMD_SERIALIZE_KERNEL
unset SENSENOVA_LAYER3_DIAG SENSENOVA_LAYER3_KV_AUDIT
unset SENSENOVA_STAGE12_REF SENSENOVA_STAGE12_AUDIT
unset SENSENOVA_SPLIT_PHASE_DIAG SENSENOVA_L3_REAL_CAPTURE
unset SENSENOVA_CAPTURE_INVALID_KV_INDICES SENSENOVA_L3_CAPTURE_DIR
unset SENSENOVA_TRACE_PREFILL SENSENOVA_TRACE_DECODE
unset SENSENOVA_DEBUG_BYPASS_MHC SENSENOVA_GDN_TORCH_FALLBACK
bmm="${SENSENOVA_FUSED_BMM:-1}"
[[ "$bmm" =~ ^[01]$ ]] || { echo "SENSENOVA_FUSED_BMM must be 0 or 1"; exit 1; }
# Clear inherited SenseNova experiment flags and enable only V2 fusion.
for key in ${!SENSENOVA_@}; do
    unset "$key"
done
export SENSENOVA_FUSED_SINKHORN=1
export SENSENOVA_FUSED_BMM="$bmm"
export SENSENOVA_V3_BMM_DEBUG=1
echo "SENSENOVA_FUSED_BMM=$SENSENOVA_FUSED_BMM"
unset ROCBLAS_TENSILE_LIBPATH
unset ROCBLAS_LAYER ROCBLAS_LOG_BENCH_PATH

# Preserve the previous launch log, if any.
if [ -f "$V2/server.log" ]; then
    mv "$V2/server.log" "$V2/server_$(date +%Y%m%d_%H%M%S_%N).log"
fi

python3 - "$SRC" <<'CHECK'
from importlib.util import find_spec
from pathlib import Path
import sys
for name in ("sensenova_loop","sensenova_mhc_triton","sensenova_mhc_bmm_triton"):
    spec=find_spec("sglang.srt.models."+name)
    target=Path(sys.argv[1])/"sglang/srt/models"/(name+".py")
    if not spec or not spec.origin or Path(spec.origin).resolve()!=target.resolve():
        raise SystemExit("Wrong module path: "+name)
CHECK
nohup setsid python3 -u -m sglang.launch_server \
    --model-path "$MODEL" \
    --trust-remote-code \
    --model-impl sglang \
    --dtype bfloat16 \
    --tp-size 1 \
    --pp-size 1 \
    --attention-backend triton \
    --linear-attn-backend triton \
    --context-length 2048 \
    --max-running-requests 64 \
    --stream-interval 1 \
    --cuda-graph-max-bs 4 \
    --host 127.0.0.1 \
    --port 30000 \
    > "$V2/server.log" 2>&1 < /dev/null &

echo $! > "$V2/server.pid"
echo "SGLANG_SOURCE=$SRC"
echo "SENSENOVA_FUSED_SINKHORN=$SENSENOVA_FUSED_SINKHORN"
echo "SERVER_PID=$(cat "$V2/server.pid")"
echo "SERVER_LOG=$V2/server.log"
echo "Check readiness: curl --noproxy '*' -fsS http://127.0.0.1:30000/model_info"
