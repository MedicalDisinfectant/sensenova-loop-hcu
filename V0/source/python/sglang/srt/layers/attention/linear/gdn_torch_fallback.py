"""Experimental SenseNova GDN Torch fallback.

Only supports batch=1, no prefix reuse, ordinary prefill/decode.
Does not use Triton for GDN Conv/SSM computation.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def torch_gdn_forward(
    layer,
    mixed_qkv,
    a,
    b,
    conv_pool,
    ssm_pool,
    indices,
    *,
    is_decode,
    prefix_lens=None,
):
    if indices.numel() != 1:
        raise RuntimeError(
            "Torch GDN fallback only supports batch=1"
        )

    if prefix_lens is not None:
        if torch.as_tensor(prefix_lens).max().item() != 0:
            raise RuntimeError(
                "Torch GDN fallback does not support prefix reuse"
            )

    slot = int(indices.reshape(-1)[0].item())
    if not 0 <= slot < conv_pool.shape[0]:
        print("========== INVALID GDN SLOT ==========", flush=True)
        print("LAYER_ID:", getattr(layer, "layer_id", None),
              flush=True)
        print("INDICES:", indices.detach().cpu().tolist(),
              flush=True)
        print("INDICES_DTYPE:", indices.dtype, flush=True)
        print("INDICES_SHAPE:", tuple(indices.shape), flush=True)
        print("CONV_POOL_SHAPE:", tuple(conv_pool.shape),
              flush=True)
        print("SSM_POOL_SHAPE:", tuple(ssm_pool.shape),
              flush=True)
        print("QKV_SHAPE:", tuple(mixed_qkv.shape),
              flush=True)
        print("IS_DECODE:", is_decode, flush=True)
        print("======================================",
              flush=True)
        raise RuntimeError(f"Invalid GDN cache slot: {slot}")

    if mixed_qkv.ndim != 2:
        raise RuntimeError(
            f"Unexpected QKV shape: {mixed_qkv.shape}"
        )

    # [T, D] -> [1, D, T]
    x = mixed_qkv.T.unsqueeze(0)
    t, channels = mixed_qkv.shape

    weight = layer.conv_weights
    if isinstance(weight, (tuple, list)):
        raise RuntimeError("Grouped conv weights unsupported")

    if weight.ndim == 3 and weight.shape[1] == 1:
        weight = weight.squeeze(1)

    kernel_width = weight.shape[-1]
    state_width = conv_pool.shape[-1]

    if conv_pool.shape[1] != channels:
        raise RuntimeError("Conv channel layout mismatch")

    # SGLang typically stores K-1 historical tokens.
    if state_width != kernel_width - 1:
        raise RuntimeError(
            f"Unsupported conv window: "
            f"state={state_width}, kernel={kernel_width}"
        )

    if is_decode and t != 1:
        raise RuntimeError(
            "Only one-token decode is supported"
        )

    old_conv = (
        conv_pool[slot:slot + 1]
        if is_decode
        else torch.zeros_like(conv_pool[slot:slot + 1])
    )

    conv_input = torch.cat([old_conv, x], dim=-1)

    # Update conv state explicitly.
    conv_pool[slot].copy_(
        conv_input[0, :, -state_width:]
    )

    y = F.conv1d(
        conv_input.to(weight.dtype),
        weight.unsqueeze(1),
        bias=layer.bias,
        groups=channels,
    )
    if layer.activation == "silu":
        y = F.silu(y)
    elif layer.activation not in (None, "identity"):
        raise RuntimeError(
            f"Unsupported activation: {layer.activation}"
        )

    y = y.to(mixed_qkv.dtype)
    y = y.transpose(1, 2)

    q, k, v = torch.split(
        y,
        [layer.q_dim, layer.k_dim, layer.v_dim],
        dim=-1,
    )

    q = q.reshape(t, layer.num_q_heads, layer.head_q_dim)
    k = k.reshape(t, layer.num_k_heads, layer.head_k_dim)
    v = v.reshape(t, layer.num_v_heads, layer.head_v_dim)

    if layer.num_v_heads % layer.num_k_heads:
        raise RuntimeError("GDN head ratio unsupported")

    ratio = layer.num_v_heads // layer.num_k_heads
    if ratio > 1:
        q = q.repeat_interleave(ratio, dim=1)
        k = k.repeat_interleave(ratio, dim=1)

    if q.shape[1] != layer.num_v_heads:
        raise RuntimeError("Q/V head count mismatch")

    def l2norm(z):
        return z * torch.rsqrt(
            z.square().sum(-1, keepdim=True) + 1e-6
        )

    # Match Transformers reference:
    # l2norm in input precision, recurrence in FP32.
    q = l2norm(q).float() * (layer.head_k_dim ** -0.5)
    k = l2norm(k).float()
    v = v.float()

    beta = torch.sigmoid(b.float())
    g = (
        -torch.exp(layer.A_log.float())
        * F.softplus(a.float() + layer.dt_bias.float())
    )

    if beta.shape != (t, layer.num_v_heads):
        raise RuntimeError("Unexpected beta shape")

    # SGLang stores [H, V, K].
    # Torch recurrence requires [H, K, V].
    if is_decode:
        state = (
            ssm_pool[slot]
            .transpose(-1, -2)
            .contiguous()
            .float()
        )
    else:
        state = torch.zeros(
            (layer.num_v_heads,
             layer.head_k_dim,
             layer.head_v_dim),
            device=mixed_qkv.device,
            dtype=torch.float32,
        )

    outputs = []
    for i in range(t):
        state = state * torch.exp(g[i])[:, None, None]

        kv_mem = (
            state * k[i, :, :, None]
        ).sum(dim=-2)

        delta = (
            v[i] - kv_mem
        ) * beta[i, :, None]

        state = (
            state
            + k[i, :, :, None] * delta[:, None, :]
        )

        output = (
            state * q[i, :, :, None]
        ).sum(dim=-2)

        outputs.append(output)

    # Explicitly write updated SSM state.
    ssm_pool[slot].copy_(
        state.transpose(-1, -2).to(ssm_pool.dtype)
    )

    # [1, T, H, V]
    return (
        torch.stack(outputs, dim=0)
        .to(mixed_qkv.dtype)
        .unsqueeze(0)
    )
