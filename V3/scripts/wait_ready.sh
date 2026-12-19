#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
v="${1:-v3}"
[[ "$v" == v2 || "$v" == v3 ]]
d=$(cat "$V3/$v/latest_dir.txt")
[[ "$(dirname "$d")" == "$V3/$v" ]]
pid=$(cat "$d/server.pid")
[[ "$pid" =~ ^[1-9][0-9]*$ ]]
for i in {1..300}; do
    if ! kill -0 "$pid" 2>/dev/null || ! grep -Fzxq "SENSENOVA_AB_RUN_ID=$d" "/proc/$pid/environ"; then
        echo "Launcher unavailable. Check $d/server.log"; exit 1
    fi
    if curl --max-time 3 -fs http://127.0.0.1:30000/health >/dev/null; then
        echo "Ready: $v PID=$pid"; exit 0
    fi
    sleep 2
done
echo "Check $d/server.log"; exit 1
