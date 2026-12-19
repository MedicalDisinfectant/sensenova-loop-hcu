"""SenseNova V7: fused pre-gate + 20-step Sinkhorn + pre-BMM (BF16).

Opt-in: SENSENOVA_V7_MHC_FRONT=1.
V6 model (RMS+Router, merged mHC epilogue) remains unchanged.
Fallback reproduces the V6 pre/post/sinkhorn/pre-BMM sequence exactly.
"""
import os
import torch
import triton
import triton.language as tl

from sglang.srt.models.sensenova_mhc_triton import fused_sinkhorn_2stream
from sglang.srt.models.sensenova_mhc_bmm_triton import mhc_bmm_2stream

_ENABLED = os.getenv("SENSENOVA_V7_MHC_FRONT", "0") == "1"
_DEBUG = os.getenv("SENSENOVA_V7_MHC_FRONT_DEBUG", "0") == "1"
_SEEN = set()
_H = 4096
_N = 8
_ITERATIONS = 20


@triton.jit
def _logsumexp2(a, b):
    mx = tl.maximum(a, b)
    return mx + tl.log(tl.exp(a - mx) + tl.exp(b - mx))


@triton.jit
def _sinkhorn4(x0, x1, x2, x3, ITERS: tl.constexpr):
    a = x0
    b = x1
    c = x2
    d = x3
    for it in range(ITERS):
        l0 = _logsumexp2(a, b)
        l1 = _logsumexp2(c, d)
        a = a - l0
        b = b - l0
        c = c - l1
        d = d - l1
        l0 = _logsumexp2(a, c)
        l1 = _logsumexp2(b, d)
        a = a - l0
        c = c - l0
        b = b - l1
        d = d - l1
    return tl.exp(a), tl.exp(b), tl.exp(c), tl.exp(d)


@triton.jit
def _front_fused(
    LOGITS, RESIDUAL, BRANCH, POST, MIX,
    H: tl.constexpr, BLOCK: tl.constexpr, ITERS: tl.constexpr
):
    # This matches the ONE_KERNEL path already measured by the user on BW1000:
    # M=1/4 BLOCK=256, M=80/128 BLOCK=1024.
    m = tl.program_id(0)
    tile = tl.program_id(1)
    h = tile * BLOCK + tl.arange(0, BLOCK)
    mask = h < H

    a = tl.load(LOGITS + m * 8 + 0).to(tl.float32)
    b = tl.load(LOGITS + m * 8 + 1).to(tl.float32)
    c = tl.load(LOGITS + m * 8 + 2).to(tl.float32)
    d = tl.load(LOGITS + m * 8 + 3).to(tl.float32)
    x0 = tl.load(LOGITS + m * 8 + 4).to(tl.float32)
    x1 = tl.load(LOGITS + m * 8 + 5).to(tl.float32)
    x2 = tl.load(LOGITS + m * 8 + 6).to(tl.float32)
    x3 = tl.load(LOGITS + m * 8 + 7).to(tl.float32)

    p0 = tl.sigmoid(a).to(tl.bfloat16).to(tl.float32)
    p1 = tl.sigmoid(b).to(tl.bfloat16).to(tl.float32)

    r0 = tl.load(RESIDUAL + m * 2 * H + h,
                 mask=mask, other=0).to(tl.float32)
    r1 = tl.load(RESIDUAL + m * 2 * H + H + h,
                 mask=mask, other=0).to(tl.float32)
    branch = (p0 * r0 + p1 * r1).to(tl.bfloat16)
    tl.store(BRANCH + m * H + h, branch, mask=mask)

    # Only tile 0 commits post/mix. All tiles duplicate scalar loads;
    # profitable for BS1/4/80 in measured standalone Graph tests.
    if tile == 0:
        post0 = 2.0 * tl.sigmoid(c)
        post1 = 2.0 * tl.sigmoid(d)
        w0, w1, w2, w3 = _sinkhorn4(x0, x1, x2, x3, ITERS)
        tl.store(POST + m * 2 + 0, post0)
        tl.store(POST + m * 2 + 1, post1)
        tl.store(MIX + m * 4 + 0, w0)
        tl.store(MIX + m * 4 + 1, w1)
        tl.store(MIX + m * 4 + 2, w2)
        tl.store(MIX + m * 4 + 3, w3)


def _v6_reference(
    logits, residual, iterations, fixed_identity, streams,
    use_fused_sinkhorn=True,
):
    """Exact V6 pre/post/mix/pre-BMM behavior, including both Sinkhorn paths.

    In fixed_identity mode, Router logits have only 2*streams channels:
    never attempt to unflatten a nonexistent mix section.
    """
    pre = logits[..., :streams].sigmoid()
    post = 2 * logits[..., streams:2 * streams].sigmoid()
    if fixed_identity:
        mix = torch.eye(streams, device=logits.device, dtype=torch.float32)
        mix = mix.expand(*logits.shape[:-1], streams, streams)
    else:
        mix = logits[..., 2 * streams:].unflatten(
            -1, (streams, streams)
        )
        if use_fused_sinkhorn:
            mix = fused_sinkhorn_2stream(mix, iterations=iterations)
        else:
            for _ in range(iterations):
                mix = mix - torch.logsumexp(mix, dim=-1, keepdim=True)
                mix = mix - torch.logsumexp(mix, dim=-2, keepdim=True)
            mix = mix.exp()
    branch = mhc_bmm_2stream(
        pre.to(residual.dtype).unsqueeze(-2), residual
    ).squeeze(-2)
    return branch, mix, post


def _unsupported(logits, residual, iterations, fixed_identity, streams, use_fused_sinkhorn=True):
    if not _ENABLED:
        return "disabled"
    if not use_fused_sinkhorn:
        return "reference_sinkhorn_selected"
    if fixed_identity:
        return "fixed_identity"
    if streams != 2:
        return "non_two_streams"
    if iterations != _ITERATIONS:
        return "non_default_iterations"
    if not isinstance(logits, torch.Tensor) or not isinstance(residual, torch.Tensor):
        return "not_tensors"
    if logits.device.type != "cuda" or residual.device.type != "cuda":
        return "not_cuda_or_hcu"
    if logits.device != residual.device:
        return "different_devices"
    if logits.ndim != 2 or logits.shape[-1] != _N:
        return "logits_shape"
    if residual.ndim != 3 or tuple(residual.shape[1:]) != (2, _H):
        return "residual_shape"
    if logits.shape[0] != residual.shape[0]:
        return "row_mismatch"
    if logits.dtype != torch.float32 or residual.dtype != torch.bfloat16:
        return "dtype"
    if not logits.is_contiguous() or not residual.is_contiguous():
        return "noncontiguous"
    if torch.is_grad_enabled() and (logits.requires_grad or residual.requires_grad):
        return "autograd"
    return None


def mhc_front_2stream(
    logits, residual, iterations=20, fixed_identity=False,
    streams=2, use_fused_sinkhorn=True,
):
    """Return (branch BF16 [M,4096], mix FP32 [M,2,2], post FP32 [M,2])."""
    reason = _unsupported(
        logits, residual, iterations, fixed_identity, streams,
        use_fused_sinkhorn=use_fused_sinkhorn,
    )
    if _DEBUG:
        key = (
            "FASTPATH" if reason is None else "FALLBACK",
            tuple(getattr(logits, "shape", ())),
            tuple(getattr(residual, "shape", ())), reason
        )
        if key not in _SEEN and len(_SEEN) < 48:
            _SEEN.add(key)
            print("SENSENOVA_V7_MHC_FRONT_" + key[0] + ": "
                  + repr(key[1:]), flush=True)
    if reason is not None:
        return _v6_reference(logits, residual, iterations, fixed_identity, streams, use_fused_sinkhorn=use_fused_sinkhorn)

    m = residual.shape[0]
    branch = torch.empty(
        (m, _H), device=residual.device, dtype=torch.bfloat16)
    mix = torch.empty(
        (m, 2, 2), device=logits.device, dtype=torch.float32)
    post = torch.empty(
        (m, 2), device=logits.device, dtype=torch.float32)
    block = 256 if m <= 4 else 1024
    _front_fused[(m, triton.cdiv(_H, block))](
        logits, residual, branch, post, mix,
        H=_H, BLOCK=block, ITERS=_ITERATIONS, num_warps=4
    )
    return branch, mix, post
