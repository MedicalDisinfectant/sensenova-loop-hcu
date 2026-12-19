"""
SenseNova mHC 2-stream BF16 residual mixer for Hygon BW1000.

Enabled only with SENSENOVA_FUSED_BMM=1.
Fast path: contiguous W[M,1|2,2], X[M,2,4096] with BF16 inputs.
All unsupported shapes/layouts/dtypes return to the original torch.bmm.
The original V1/V2 files are not touched by this module.
"""
import os

import torch
import triton
import triton.language as tl


_ENABLED = os.environ.get("SENSENOVA_FUSED_BMM", "0") == "1"
_DEBUG = os.environ.get("SENSENOVA_V3_BMM_DEBUG", "0") == "1"
_SEEN = set()


@triton.jit
def _mhc_mix_2stream(
    W, X, Y,
    H: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    m = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < H

    x0 = tl.load(X + m * 2 * H + c, mask=mask, other=0).to(tl.float32)
    x1 = tl.load(X + m * 2 * H + H + c, mask=mask, other=0).to(tl.float32)

    w00 = tl.load(W + m * R * 2).to(tl.float32)
    w01 = tl.load(W + m * R * 2 + 1).to(tl.float32)
    y0 = w00 * x0 + w01 * x1
    tl.store(Y + m * R * H + c, y0, mask=mask)

    if R == 2:
        w10 = tl.load(W + m * R * 2 + 2).to(tl.float32)
        w11 = tl.load(W + m * R * 2 + 3).to(tl.float32)
        y1 = w10 * x0 + w11 * x1
        tl.store(Y + m * R * H + H + c, y1, mask=mask)


def _supported(weights: torch.Tensor, residual: torch.Tensor) -> bool:
    if not _ENABLED:
        return False
    if not isinstance(weights, torch.Tensor) or not isinstance(residual, torch.Tensor):
        return False
    if weights.device.type != "cuda" or residual.device.type != "cuda":
        return False
    if weights.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return False
    if weights.ndim != 3 or residual.ndim != 3:
        return False
    if weights.shape[0] < 1 or weights.shape[0] != residual.shape[0]:
        return False
    if weights.shape[1] not in (1, 2) or weights.shape[2] != 2:
        return False
    if residual.shape[1] != 2 or residual.shape[2] != 4096:
        return False
    if not weights.is_contiguous() or not residual.is_contiguous():
        return False
    return True


def mhc_bmm_2stream(weights: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for torch.bmm ONLY for the two SenseNova mHC sites.

    Output is a fresh BF16 contiguous tensor [M, R, 4096].
    Fallback retains torch.bmm behavior including dtype/shape errors.
    """
    fast = _supported(weights, residual)
    if _DEBUG:
        key = (
            "FASTPATH" if fast else "FALLBACK",
            tuple(weights.shape) if hasattr(weights, "shape") else "?",
            tuple(residual.shape) if hasattr(residual, "shape") else "?",
            str(getattr(weights, "dtype", None)),
            bool(weights.is_contiguous()) if isinstance(weights, torch.Tensor) else None,
            bool(residual.is_contiguous()) if isinstance(residual, torch.Tensor) else None,
        )
        if key not in _SEEN and len(_SEEN) < 16:
            _SEEN.add(key)
            print("SENSENOVA_V3_BMM_" + key[0] + ": " + str(key[1:]), flush=True)

    if not fast:
        return torch.bmm(weights, residual)

    m, rows, _ = weights.shape
    h = residual.shape[-1]
    out = torch.empty((m, rows, h), device=residual.device, dtype=residual.dtype)
    _mhc_mix_2stream[(m, triton.cdiv(h, 512))](
        weights, residual, out,
        H=h, R=rows, BLOCK=512, num_warps=4,
    )
    return out
