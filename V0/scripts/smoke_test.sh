#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/common_env.sh"
"$PYTHON_BIN" "$V0_ROOT/validation/smoke_test.py"
