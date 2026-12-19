#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
HOME_V7="$(cd .. && pwd -P)"
VERSION="${1:-}"
[[ "$VERSION" == v6 || "$VERSION" == v7 ]] || { echo "Usage: $0 {v6|v7}"; exit 2; }
SRC="$(realpath "$HOME_V7/../V6/runtime/python")"
set +u
source "${DTK_ROOT:-/opt/dtk}/env.sh"
set -u
source "$HOME_V7/../V6/scripts/ab_env.sh"
unset ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH
export SPT_NOENV=1
(cd "${DTK_ROOT:-/opt/dtk}" && sha256sum -c "$HOME_V7/config/verified_original_library.sha256") > /dev/null
if [[ "$VERSION" == v7 ]]; then
    export ROCBLAS_TENSILE_LIBPATH="${TUNED_LIBRARY_DIR:?Set TUNED_LIBRARY_DIR}"
    test -d "$ROCBLAS_TENSILE_LIBPATH"
    export ROCBLAS_TENSILE_LIBPATH="$(realpath "$ROCBLAS_TENSILE_LIBPATH")"
    (cd "$ROCBLAS_TENSILE_LIBPATH" && sha256sum -c "$HOME_V7/config/verified_tuned_library.sha256") > /dev/null
else
    unset ROCBLAS_TENSILE_LIBPATH
fi
export PYTHONPATH="$SRC"
export SENSENOVA_V7_MHC_FRONT=1
# Diagnostic-only launch; formal capture rejects DEBUG=1.
DEBUG="${SENSENOVA_AB_DEBUG:-0}"
[[ "$DEBUG" == 0 || "$DEBUG" == 1 ]]
export SENSENOVA_V3_BMM_DEBUG="$DEBUG"
export SENSENOVA_V4_ROUTER_DEBUG="$DEBUG"
export SENSENOVA_V5_ROUTER_NORM_DEBUG="$DEBUG"
export SENSENOVA_V6_MHC_MERGE_DEBUG="$DEBUG"
export SENSENOVA_V7_MHC_FRONT_DEBUG="$DEBUG"
python3 "$HOME_V7/../V6/validation/check_sources.py" v6 --resolve
mkdir -p "$HOME_V7/runtime/v6" "$HOME_V7/runtime/v7"
for v in v6 v7; do
    ptr="$HOME_V7/runtime/$v/latest_dir.txt"
    if [[ -f "$ptr" ]]; then
        d="$(cat "$ptr")"
        if [[ -f "$d/server.pid" ]] && kill -0 "$(cat "$d/server.pid")" 2>/dev/null; then
            echo "STOP: recorded server PID still alive: $d. Inspect it first."; exit 1
        fi
    fi
done
python3 - <<'PY'
import socket
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    s.bind(("127.0.0.1",30000))
PY
D="$HOME_V7/runtime/$VERSION/$(date +%Y%m%d_%H%M%S_%N)"
mkdir "$D"
if [[ "$VERSION" == v7 ]]; then
    find "$ROCBLAS_TENSILE_LIBPATH" -type f -print0 | sort -z | xargs -0 sha256sum > "$D/library_config.sha256"
else
    cp "$HOME_V7/config/verified_original_library.sha256" "$D/library_config.sha256"
fi
export SENSENOVA_AB_RUN_ID="$D"
printf '%s\n' "$D" > "$HOME_V7/runtime/$VERSION/latest_dir.txt"
ARGS=(--model-path "${MODEL_PATH:-/SenseNova-Loop-9B}" --trust-remote-code --model-impl sglang
    --dtype bfloat16 --tp-size 1 --pp-size 1
    --attention-backend triton --linear-attn-backend triton
    --context-length 2048 --max-running-requests 64 --stream-interval 1
    --cuda-graph-max-bs 4 --random-seed 20261127 --host 127.0.0.1 --port 30000)
printf '%s\n' "version=$VERSION" "debug=$DEBUG" "random_seed=20261127" > "$D/launch_meta.txt"
printf '%q ' python3 -u -m sglang.launch_server "${ARGS[@]}" > "$D/launch_cmdline.txt"
printf '\n' >> "$D/launch_cmdline.txt"
cd "$SRC"
nohup setsid python3 -u -m sglang.launch_server "${ARGS[@]}" \
    > "$D/server.log" 2>&1 < /dev/null &
echo $! > "$D/server.pid"
echo "STARTED $VERSION PID=$(cat "$D/server.pid") DEBUG=$DEBUG"
echo "RUN_DIR=$D"
echo "tail -f '$D/server.log'"
echo "After ready: curl -fsS http://127.0.0.1:30000/health"
