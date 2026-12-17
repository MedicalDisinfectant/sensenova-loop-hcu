#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../scripts/common_env.sh"
echo "========== TORCH GPU CHECK =========="

"$PYTHON_BIN" - <<'PY'
import torch
import importlib.util

print("TORCH:", torch.__version__)
print("HIP:", torch.version.hip)
print("TORCH_PATH:", torch.__file__)
print("GPU_AVAILABLE:", torch.cuda.is_available())
print("GPU_COUNT:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("DEVICE:", torch.cuda.get_device_name(0))
    p = torch.cuda.get_device_properties(0)
    print("TOTAL_MEMORY_GIB:", p.total_memory / 1024**3)

    a = torch.ones(
        (1024, 1024),
        dtype=torch.bfloat16,
        device="cuda:0"
    )
    b = a @ a
    torch.cuda.synchronize()

    print("BF16_GEMM_RESULT:", b[0, 0].item())
    assert b[0, 0].item() == 1024
    print("BF16_GPU_TEST_PASS")

try:
    import transformers
    print("TRANSFORMERS:", transformers.__version__)

    from transformers.models.qwen3_5 import modeling_qwen3_5
    print("QWEN3_5_IMPORT_PASS")
except Exception as e:
    print("TRANSFORMERS_CHECK_ERROR:", repr(e))

for name in ("fla", "causal_conv1d", "flash_attn"):
    print(name, "INSTALLED:", importlib.util.find_spec(name) is not None)

print("ENVIRONMENT_CHECK_COMPLETE")
PY

