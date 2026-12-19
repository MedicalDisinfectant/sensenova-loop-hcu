#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
bash "$HERE/scripts/wait_ready.sh"
cd "$V2"
PYTHONPATH="$SRC" NO_PROXY=127.0.0.1 no_proxy=127.0.0.1 python3 "$HERE/benchmark/bench_sensenova_v2_6cases.py"
