#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/common_env.sh"
require_model
require_source
mkdir -p "$RUN_DIR"
if [[ -s "$RUN_DIR/server.pid" ]] && kill -0 "$(cat "$RUN_DIR/server.pid")" 2>/dev/null; then
    echo "Existing server PID: $(cat "$RUN_DIR/server.pid"); stop it first." >&2
    exit 1
fi
"$PYTHON_BIN" - "$PORT" <<'PY'
import socket, sys
port = int(sys.argv[1])
assert 0 < port < 65536
with socket.socket() as s:
    s.settimeout(1)
    if s.connect_ex(("127.0.0.1", port)) == 0:
        raise SystemExit(f"Port {port} is occupied.")
PY
case "$GRAPH_MODE" in
    off) GRAPH_ARGS=(--disable-cuda-graph);;
    on) GRAPH_ARGS=(--cuda-graph-backend-decode full --disable-prefill-cuda-graph
                    --cuda-graph-max-bs 4 --cuda-graph-bs 1 2 4);;
    *) echo "GRAPH_MODE must be off or on" >&2; exit 2;;
esac
ARGS=(--model-path "$MODEL_PATH" --trust-remote-code --model-impl sglang
      --dtype bfloat16 --tp-size 1 --pp-size 1
      --attention-backend triton --linear-attn-backend triton
      --context-length "$CONTEXT_LENGTH" --max-running-requests "$MAX_RUNNING_REQUESTS"
      --stream-interval 1 --random-seed "$RANDOM_SEED"
      --host "$HOST" --port "$PORT" "${GRAPH_ARGS[@]}")
if [[ -f "$RUN_DIR/server.log" ]]; then
    mv "$RUN_DIR/server.log" "$RUN_DIR/server_$(date +%Y%m%d_%H%M%S_%N).log"
fi
printf '%q ' "$PYTHON_BIN" -u -m sglang.launch_server "${ARGS[@]}" > "$RUN_DIR/launch_cmdline.txt"
printf '\n' >> "$RUN_DIR/launch_cmdline.txt"
printf 'GRAPH_MODE=%s\nSOURCE=%s\nMODEL=%s\n' "$GRAPH_MODE" "$SGLANG_PYTHON_PATH" "$MODEL_PATH" > "$RUN_DIR/launch_meta.txt"
cd "$SGLANG_PYTHON_PATH"
nohup "$PYTHON_BIN" -u -m sglang.launch_server "${ARGS[@]}" \
    > "$RUN_DIR/server.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/server.pid"
echo "SERVER_PID=$(cat "$RUN_DIR/server.pid")"
echo "SERVER_LOG=$RUN_DIR/server.log"
echo "Check readiness: curl --noproxy '*' -fsS $BASE_URL/health"
