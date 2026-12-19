#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
for i in {1..300}; do
    if curl --noproxy '*' --max-time 3 -fs http://127.0.0.1:30000/model_info; then exit 0; fi
    sleep 2
done
echo "Check $V1/server.log"
exit 1
