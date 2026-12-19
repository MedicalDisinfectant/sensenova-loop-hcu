#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
bash "$HERE/scripts/wait_ready.sh"
python3 "$HERE/validation/smoke_test.py"
