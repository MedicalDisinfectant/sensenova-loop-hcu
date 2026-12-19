#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
pid=$(cat "$V2/server.pid")
[[ "$pid" =~ ^[1-9][0-9]*$ ]]
for i in {1..300}; do
    if ! kill -0 "$pid" 2>/dev/null || [[ "$(readlink -f "/proc/$pid/cwd")" != "$SRC" ]]; then
        echo "V2 process unavailable. Check $V2/server.log"; exit 1
    fi
    if curl --noproxy '*' --max-time 3 -fs http://127.0.0.1:30000/model_info; then exit 0; fi
    sleep 2
done
echo "Check $V2/server.log"
exit 1
