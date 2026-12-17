#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/common_env.sh"
require_model
"$PYTHON_BIN" -u "$V0_ROOT/benchmark/bench_sensenova_native_torch_6cases.py" "$@"
