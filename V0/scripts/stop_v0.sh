#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/common_env.sh"
if [[ ! -s "$RUN_DIR/server.pid" ]]; then echo "No server PID file."; exit 0; fi
pid="$(cat "$RUN_DIR/server.pid")"
[[ "$pid" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid PID" >&2; exit 1; }
if ! kill -0 "$pid" 2>/dev/null; then rm -f "$RUN_DIR/server.pid"; echo "Server already stopped."; exit 0; fi
"$PYTHON_BIN" - "$pid" "$SGLANG_PYTHON_PATH" "$PORT" <<'PY'
import sys
from pathlib import Path
pid, source, port = sys.argv[1:]
p = Path("/proc") / pid
cmd = p.joinpath("cmdline").read_bytes().split(b"\0")
env = dict(x.split(b"=",1) for x in p.joinpath("environ").read_bytes().split(b"\0") if b"=" in x)
assert b"sglang.launch_server" in cmd, "PID does not identify a SGLang launcher"
assert b"--port" in cmd and cmd[cmd.index(b"--port")+1] == port.encode(), "Port mismatch"
assert Path(env[b"PYTHONPATH"].decode().split(":")[0]).resolve() == Path(source).resolve(), "Source mismatch"
PY
kill -TERM "$pid"
for ((i=0;i<60;i++)); do
    if ! kill -0 "$pid" 2>/dev/null || [[ "$(ps -o stat= -p "$pid" 2>/dev/null || true)" == Z* ]]; then
        rm -f "$RUN_DIR/server.pid"; echo "Server stopped."; exit 0
    fi
    sleep 1
done
echo "Server still running; inspect PID $pid and worker processes manually." >&2
exit 1
