#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# Verify the bundled source without importing any GPU dependencies.
(cd "$HERE/../source" && sha256sum --quiet -c SHA256SUMS.txt)
echo "BUNDLED_SOURCE_SHA256_PASS"
if [[ "${1:-}" == "--verify-only" ]]; then exit 0; fi
source "$HERE/common_env.sh"
require_source
require_model
"$PYTHON_BIN" - <<'PY'
import sys, os
from pathlib import Path
import torch, triton, sglang
print("Python:", sys.version.split()[0])
print("Torch:", torch.__version__, "HIP:", torch.version.hip)
print("Triton:", triton.__version__)
print("SGLang:", sglang.__file__)
assert Path(sglang.__file__).resolve().is_relative_to(Path(os.environ["SGLANG_PYTHON_PATH"]).resolve())
assert torch.cuda.is_available(), "Compatible HCU runtime unavailable"
assert torch.version.hip, "Expected HIP/HCU PyTorch"
print("Device:", torch.cuda.get_device_name(0))
PY
echo "RESTORE_SOURCE_PASS"
echo "SOURCE=$SGLANG_PYTHON_PATH"
echo "MODEL=$MODEL_PATH"
