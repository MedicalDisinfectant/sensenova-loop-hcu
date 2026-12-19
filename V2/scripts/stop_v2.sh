#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
pid=$(cat "$V2/server.pid")
[[ "$pid" =~ ^[1-9][0-9]*$ && "$pid" -gt 1 ]]
[[ "$(readlink -f "/proc/$pid/cwd")" == "$SRC" ]]
grep -Fxqz 'sglang.launch_server' "/proc/$pid/cmdline"
kill -TERM "$pid"
echo "Sent TERM to $pid"
