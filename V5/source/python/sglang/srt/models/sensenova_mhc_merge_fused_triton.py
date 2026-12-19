"""SenseNova V6 BF16 mHC merge fusion: BMM + update * post + add.

Keeps V5 RouterNorm fusion, V3 mHC BMM fallback, original BF16 weights,
and existing V2 tuned rocBLAS unchanged.

SENSENOVA_V6_MHC_MERGE=1 enables the restricted [M,2,4096] BF16 fastpath.
Nonmatching shapes/strides/dtypes/autograd fall back to exact V5 merge.
"""
import os
import torch
import triton
import triton.language as tl

from sglang.srt.models.sensenova_mhc_bmm_triton import mhc_bmm_2stream

_ENABLED = os.environ.get("SENSENOVA_V6_MHC_MERGE", "0") == "1"
_DEBUG = os.environ.get("SENSENOVA_V6_MHC_MERGE_DEBUG", "0") == "1"
_SEEN = set()
_H = 4096


@triton.jit
def _mhc_merge_epilogue_bf16(
    MIX, RESIDUAL, POST, BRANCH, OUTPUT,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    # Same kernel as the standalone V6 probe that matched V5 BF16 output
    # bit-for-bit on the user's BW1000 across M1/4/80/128 and two scales.
    m = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = h < H

    r0 = tl.load(RESIDUAL + m * 2 * H + h,
                 mask=mask, other=0).to(tl.float32)
    r1 = tl.load(RESIDUAL + m * 2 * H + H + h,
                 mask=mask, other=0).to(tl.float32)
    branch = tl.load(BRANCH + m * H + h,
                     mask=mask, other=0).to(tl.float32)

    w00 = tl.load(MIX + m * 4 + 0).to(tl.bfloat16).to(tl.float32)
    w01 = tl.load(MIX + m * 4 + 1).to(tl.bfloat16).to(tl.float32)
    w10 = tl.load(MIX + m * 4 + 2).to(tl.bfloat16).to(tl.float32)
    w11 = tl.load(MIX + m * 4 + 3).to(tl.bfloat16).to(tl.float32)
    p0 = tl.load(POST + m * 2 + 0).to(tl.bfloat16).to(tl.float32)
    p1 = tl.load(POST + m * 2 + 1).to(tl.bfloat16).to(tl.float32)

    # Match V5's three BF16 rounding boundaries rather than
    # rounding only at the very end:
    # (1) V3 BMM output, (2) update product, (3) final output.
    mixed0 = (w00 * r0 + w01 * r1).to(tl.bfloat16).to(tl.float32)
    mixed1 = (w10 * r0 + w11 * r1).to(tl.bfloat16).to(tl.float32)
    update0 = (p0 * branch).to(tl.bfloat16).to(tl.float32)
    update1 = (p1 * branch).to(tl.bfloat16).to(tl.float32)
    o0 = (mixed0 + update0).to(tl.bfloat16)
    o1 = (mixed1 + update1).to(tl.bfloat16)

    tl.store(OUTPUT + m * 2 * H + h, o0, mask=mask)
    tl.store(OUTPUT + m * 2 * H + H + h, o1, mask=mask)


def _fallback(branch, residual, mix, post):
    """Exact V5 merge computation in its original evaluation order."""
    mixed = mhc_bmm_2stream(mix.to(residual.dtype), residual)
    update = post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)
    return (mixed + update).flatten(-2)


def _reason(branch, residual, mix, post):
    if not _ENABLED:
        return "disabled"
    tensors = (branch, residual, mix, post)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return "non_tensor"
    if any(t.device.type != "cuda" for t in tensors):
        return "non_cuda_or_hcu"
    if len({str(t.device) for t in tensors}) != 1:
        return "different_devices"
    if residual.ndim != 3 or tuple(residual.shape[1:]) != (2, _H):
        return "residual_shape"
    m = residual.shape[0]
    if branch.shape != (m, _H):
        return "branch_shape"
    if mix.shape != (m, 2, 2):
        return "mix_shape"
    if post.shape != (m, 2):
        return "post_shape"
    if residual.dtype != torch.bfloat16 or branch.dtype != torch.bfloat16:
        return "residual_or_branch_dtype"
    if mix.dtype != torch.float32 or post.dtype != torch.float32:
        return "mix_or_post_dtype"
    if any(not t.is_contiguous() for t in tensors):
        return "non_contiguous"
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return "autograd"
    return None


def mhc_merge_2stream(branch, residual, mix, post):
    """Fused mHC post-branch merge, input residual already unflattened."""
    reason = _reason(branch, residual, mix, post)
    if _DEBUG and len(_SEEN) < 48:
        key = (
            "FASTPATH" if reason is None else "FALLBACK",
            tuple(residual.shape) if isinstance(residual, torch.Tensor) else "?",
            str(getattr(residual, "dtype", "?")), reason
        )
        if key not in _SEEN:
            _SEEN.add(key)
            print("SENSENOVA_V6_MHC_MERGE_" + key[0] + ": " + repr(key[1:]),
                  flush=True)
    if reason is not None:
        return _fallback(branch, residual, mix, post)

    m = residual.shape[0]
    output = torch.empty((m, 2 * _H),
                         device=residual.device, dtype=residual.dtype)
    block = 256 if m <= 4 else 1024
    _mhc_merge_epilogue_bf16[(m, triton.cdiv(_H, block))](
        mix, residual, post, branch, output,
        H=_H, BLOCK=block, num_warps=4
    )
    return output
