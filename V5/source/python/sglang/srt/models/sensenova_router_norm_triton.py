"""SenseNova V5-B fused RMSNorm + FP32 mHC Router Linear (8192 -> 8).

Verified mathematical intent from V4 source audit:
    flat = hidden_states.float()
    normalized = flat * rsqrt(mean(flat**2) + 1e-6)
    logits = V4_router_linear_8(normalized, weight_fp32, bias_fp32)

V5-B changes floating point evaluation order: it computes dot(x,W)*inv_rms+b
rather than dot(x*inv_rms,W)+b. Use only after validating numerical error,
GDN/mHC state stability, and end-to-end multimodal accuracy.

Opt-in: SENSENOVA_V5_ROUTER_NORM=1. All unsupported cases safely use V4 code.
"""
import os
import torch
import triton
import triton.language as tl
from sglang.srt.models.sensenova_router_linear_triton import router_linear_8

_ENABLED = os.environ.get("SENSENOVA_V5_ROUTER_NORM", "0") == "1"
_DEBUG = os.environ.get("SENSENOVA_V5_ROUTER_NORM_DEBUG", "0") == "1"
_SEEN = set()
_K = 8192
_N = 8
_EPS = 1e-6


@triton.jit
def _rms_router_8_fused(X, W, B, Y,
                        H: tl.constexpr, N_OUT: tl.constexpr,
                        EPSILON: tl.constexpr, BK: tl.constexpr):
    # Same reduction layout as the standalone V5-B probe:
    # program_id(0) = token row, program_id(1) = Router output channel.
    # Each CTA independently computes RMS and an 8192-wide dot.
    row = tl.program_id(0)
    ch = tl.program_id(1)
    i = tl.arange(0, BK)
    sum_sq = tl.full((BK,), 0.0, tl.float32)
    sum_dot = tl.full((BK,), 0.0, tl.float32)
    for block in range(tl.cdiv(H, BK)):
        k = block * BK + i
        xx = tl.load(X + row * H + k, mask=k < H, other=0).to(tl.float32)
        ww = tl.load(W + ch * H + k, mask=k < H, other=0).to(tl.float32)
        sum_sq += xx * xx
        sum_dot += xx * ww
    inv = tl.rsqrt(tl.sum(sum_sq, 0) / H + EPSILON)
    value = tl.sum(sum_dot, 0) * inv + tl.load(B + ch).to(tl.float32)
    tl.store(Y + row * N_OUT + ch, value)


def _fallback(hidden_states, weight, bias):
    """Exact V4 normalization order and V4 Router Linear fastpath/fallback."""
    flat = hidden_states.float()
    normalized = flat * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + _EPS
    )
    return router_linear_8(normalized, weight, bias)


def _reason(x, w, b):
    if not _ENABLED:
        return "disabled"
    if not all(isinstance(t, torch.Tensor) for t in (x, w, b)):
        return "non_tensor"
    if any(t.device.type != "cuda" for t in (x, w, b)):
        return "not_cuda_or_hcu"
    if x.dtype not in (torch.bfloat16, torch.float32):
        return "input_dtype"
    if w.dtype != torch.float32 or b.dtype != torch.float32:
        return "weight_bias_not_fp32"
    if x.ndim < 2 or x.shape[-1] != _K:
        return "input_shape"
    if w.ndim != 2 or tuple(w.shape) != (_N, _K):
        return "weight_shape"
    if b.ndim != 1 or tuple(b.shape) != (_N,):
        return "bias_shape"
    if not x.is_contiguous() or not w.is_contiguous() or not b.is_contiguous():
        return "non_contiguous"
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad or b.requires_grad):
        return "grad_enabled"
    return None


def router_norm_linear_8(hidden_states, weight, bias):
    """Single-purpose mHC Router normalization + 8-wide FP32 Linear."""
    reason = _reason(hidden_states, weight, bias)
    if _DEBUG:
        key = (
            "FASTPATH" if reason is None else "FALLBACK",
            tuple(hidden_states.shape) if isinstance(hidden_states, torch.Tensor) else "?",
            str(getattr(hidden_states, "dtype", "?")),
            reason,
        )
        if key not in _SEEN and len(_SEEN) < 32:
            _SEEN.add(key)
            print("SENSENOVA_V5_ROUTER_NORM_" + key[0] + ": " + repr(key[1:]), flush=True)

    if reason is not None:
        return _fallback(hidden_states, weight, bias)

    m = hidden_states.numel() // _K
    result = torch.empty(
        (*hidden_states.shape[:-1], _N),
        device=hidden_states.device, dtype=torch.float32
    )
    # Measured V5-B configs: BF16 M1 best BK2048, M4/M80 BK1024;
    # FP32 M1/M4 also excellent with BK1024.
    block_k = 2048 if m == 1 and hidden_states.dtype == torch.bfloat16 else 1024
    _rms_router_8_fused[(m, _N)](
        hidden_states.view(m, _K), weight, bias, result.view(m, _N),
        H=_K, N_OUT=_N, EPSILON=_EPS, BK=block_k, num_warps=4
    )
    return result
