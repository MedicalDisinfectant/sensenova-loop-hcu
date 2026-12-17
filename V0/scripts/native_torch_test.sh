#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/common_env.sh"
require_model
"$PYTHON_BIN" "$V0_ROOT/validation/sensenova_native_torch_test.py"
