"""SenseNova V4: narrow Router [M,8192] -> [M,8] Triton inference fast path.

This is not a generic replacement for F.linear.
Unsupported dtype, layout, size, device or autograd contexts fall back to F.linear.
Turn on with SENSENOVA_FUSED_ROUTER_LINEAR=1.
"""
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_ENABLED = os.environ.get("SENSENOVA_FUSED_ROUTER_LINEAR", "0") == "1"
_DEBUG = os.environ.get("SENSENOVA_V4_ROUTER_DEBUG", "0") == "1"
_SEEN = set()

@triton.jit
def _router_linear_tiny_n8(X, W, B, Y, K:tl.constexpr, N:tl.constexpr, BLOCK_K:tl.constexpr):
    row = tl.program_id(0)
    out_channel = tl.program_id(1)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_K,), 0.0, tl.float32)
    for t in range(tl.cdiv(K, BLOCK_K)):
        k = t * BLOCK_K + kk
        xx = tl.load(X + row * K + k, mask=k < K, other=0).to(tl.float32)
        ww = tl.load(W + out_channel * K + k, mask=k < K, other=0).to(tl.float32)
        acc += xx * ww
    value = tl.sum(acc, 0) + tl.load(B + out_channel).to(tl.float32)
    tl.store(Y + row * N + out_channel, value)


def _fastpath_ok(x, w, b):
    if not _ENABLED:
        return False
    if not all(isinstance(t, torch.Tensor) for t in (x, w, b)):
        return False
    if any(t.device.type != "cuda" for t in (x, w, b)):
        return False
    if x.dtype not in (torch.float32, torch.bfloat16):
        return False
    if w.dtype != x.dtype or b.dtype != x.dtype:
        return False
    if x.ndim < 2 or x.shape[-1] != 8192:
        return False
    if w.ndim != 2 or w.shape != (8, 8192):
        return False
    if b.ndim != 1 or b.shape != (8,):
        return False
    if not x.is_contiguous() or not w.is_contiguous() or not b.is_contiguous():
        return False
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad or b.requires_grad):
        return False
    return True


def router_linear_8(x, weight, bias):
    """Drop-in for the SINGLE SenseNova mHC Router F.linear(normalized, weight, bias)."""
    fast = _fastpath_ok(x, weight, bias)

    if _DEBUG:
        key = (
            "FASTPATH" if fast else "FALLBACK",
            tuple(x.shape) if isinstance(x, torch.Tensor) else "invalid",
            tuple(weight.shape) if isinstance(weight, torch.Tensor) else "invalid",
            str(getattr(x, "dtype", None)),
            bool(x.is_contiguous()) if isinstance(x, torch.Tensor) else None,
        )
        if key not in _SEEN and len(_SEEN) < 24:
            _SEEN.add(key)
            print("SENSENOVA_V4_ROUTER_" + key[0] + ": " + str(key[1:]), flush=True)

    if not fast:
        return F.linear(x, weight, bias)

    m = x.numel() // 8192
    result = torch.empty((*x.shape[:-1], 8), device=x.device, dtype=x.dtype)
    x2 = x.view(m, 8192)
    y2 = result.view(m, 8)
    block_k = 2048 if (m <= 4 or x.dtype == torch.bfloat16) else 1024
    _router_linear_tiny_n8[(m, 8)](
        x2, weight, bias, y2,
        K=8192, N=8, BLOCK_K=block_k, num_warps=4,
    )
    return result
