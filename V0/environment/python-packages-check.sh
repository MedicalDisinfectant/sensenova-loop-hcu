#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../scripts/common_env.sh"
echo "========== PYTHON PACKAGES =========="
"$PYTHON_BIN" -m pip show \
  torch \
  transformers \
  accelerate \
  triton \
  sglang \
  sglang-kernel \
  safetensors 2>/dev/null
