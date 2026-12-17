#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../scripts/common_env.sh"
echo "========== GPU =========="
command -v hy-smi >/dev/null && hy-smi
