# SenseNova two-stream FP32 Sinkhorn, standalone Triton POC.
# This does NOT modify the stable SGLang model.
#
# Actual router source:
# logits[..., 4:].unflatten(-1, (2, 2)) has shape [B,2,2]
# and typically strides (8,2,1), NOT (4,2,1).
#
# Keep exactly 20 rounds of row logsumexp then column logsumexp,
# followed by FP32 exp. Validate numerical differences on BW1000.
import torch
import triton
import triton.language as tl


@triton.jit
def _lse2(x, y):
    m = tl.maximum(x, y)
    return m + tl.log(tl.exp(x - m) + tl.exp(y - m))


@triton.jit
def _sinkhorn_2x2(
    X, Y,
    B: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = b < B
    base = X + b * S0

    # Each lane processes a complete 2x2 FP32 matrix.
    a = tl.load(base + 0 * S1 + 0 * S2, mask, other=0).to(tl.float32)
    z = tl.load(base + 0 * S1 + 1 * S2, mask, other=0).to(tl.float32)
    c = tl.load(base + 1 * S1 + 0 * S2, mask, other=0).to(tl.float32)
    d = tl.load(base + 1 * S1 + 1 * S2, mask, other=0).to(tl.float32)

    # Preserve the sequence of operations, not a closed-form approximation.
    for _ in range(ITERS):
        row0 = _lse2(a, z)
        row1 = _lse2(c, d)
        a = a - row0
        z = z - row0
        c = c - row1
        d = d - row1

        col0 = _lse2(a, c)
        col1 = _lse2(z, d)
        a = a - col0
        c = c - col0
        z = z - col1
        d = d - col1

    o = b * 4
    tl.store(Y + o + 0, tl.exp(a), mask)
    tl.store(Y + o + 1, tl.exp(z), mask)
    tl.store(Y + o + 2, tl.exp(c), mask)
    tl.store(Y + o + 3, tl.exp(d), mask)


@torch.no_grad()
def fused_sinkhorn_2stream(x: torch.Tensor, *, iterations: int = 20) -> torch.Tensor:
    """FP32 [B,2,2] log-Sinkhorn. Supports noncontiguous views and batch size 1+."""
    if x.ndim != 3 or tuple(x.shape[1:]) != (2, 2):
        raise ValueError(f"Expected shape [B,2,2], got {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise TypeError(f"Expected torch.float32, got {x.dtype}")
    if x.device.type != "cuda":
        raise ValueError("Requires HCU GPU tensor on the torch.cuda-compatible device")
    if x.shape[0] < 1:
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    if not 1 <= iterations <= 64:
        raise ValueError("iterations must be in [1,64]")

    b = x.shape[0]
    out = torch.empty((b, 2, 2), dtype=torch.float32, device=x.device)
    block = 64
    _sinkhorn_2x2[(triton.cdiv(b, block),)](
        x, out, b,
        x.stride(0), x.stride(1), x.stride(2),
        iterations, block,
        num_warps=4,
    )
    return out


@torch.no_grad()
def reference_sinkhorn(x: torch.Tensor, *, iterations: int = 20) -> torch.Tensor:
    y = x
    for _ in range(iterations):
        y = y - torch.logsumexp(y, dim=-1, keepdim=True)
        y = y - torch.logsumexp(y, dim=-2, keepdim=True)
    return y.exp()
