#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
HOME_V5="$(cd .. && pwd -P)"
VERSION="${1:-}"
[[ "$VERSION" == v4 || "$VERSION" == v5 ]] || { echo "Usage: $0 {v4|v5}"; exit 2; }
SRC="$(realpath "$HOME_V5/../${VERSION^^}/runtime/python")"
source "$HOME_V5/scripts/ab_env.sh"
export PYTHONPATH="$SRC"
if [[ "$VERSION" == v5 ]]; then export SENSENOVA_V6_MHC_MERGE=1; fi
# Diagnostic-only launch; formal capture rejects DEBUG=1.
DEBUG="${SENSENOVA_AB_DEBUG:-0}"
[[ "$DEBUG" == 0 || "$DEBUG" == 1 ]]
export SENSENOVA_V3_BMM_DEBUG="$DEBUG"
export SENSENOVA_V4_ROUTER_DEBUG="$DEBUG"
export SENSENOVA_V5_ROUTER_NORM_DEBUG="$DEBUG"
export SENSENOVA_V6_MHC_MERGE_DEBUG="$DEBUG"
python3 "$HOME_V5/validation/check_sources.py" "$VERSION" --resolve
mkdir -p "$HOME_V5/runtime/v4" "$HOME_V5/runtime/v5"
for v in v4 v5; do
    ptr="$HOME_V5/runtime/$v/latest_dir.txt"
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
D="$HOME_V5/runtime/$VERSION/$(date +%Y%m%d_%H%M%S_%N)"
mkdir "$D"
export SENSENOVA_AB_RUN_ID="$D"
printf '%s\n' "$D" > "$HOME_V5/runtime/$VERSION/latest_dir.txt"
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
