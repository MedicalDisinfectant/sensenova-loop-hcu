#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/common_env.sh"
for ((i=0;i<${READY_TIMEOUT:-1800};i+=2)); do
    if curl --noproxy '*' -fsS --max-time 2 "$BASE_URL/health" >/dev/null 2>&1; then echo "SERVER_READY"; exit 0; fi
    if [[ -s "$RUN_DIR/server.pid" ]] && ! kill -0 "$(cat "$RUN_DIR/server.pid")" 2>/dev/null; then
        tail -n 50 "$RUN_DIR/server.log" >&2 || true
        exit 1
    fi
    sleep 2
done
echo "Readiness timeout; inspect $RUN_DIR/server.log" >&2
exit 1
