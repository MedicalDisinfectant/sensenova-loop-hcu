# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Experimental HCU 0.5.18 BF16/TP1 text-only port of the uploaded
# SenseNova Loop PR model. NOT verified on BW1000 hardware.
#
# Design: keep HCU Qwen3.5 native attention/GDN and LayerCommunicator for
# ordinary layers; use explicit two-stream mHC around those same kernels;
# share physical weights while assigning each logical visit its own cache ID.

"""Experimental SenseNova Loop on HCU 0.5.18 (BF16, TP=PP=1 only)."""

import copy
import os
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.configs.sensenova_loop import (
    SenseNovaLoopConfig,
    SenseNovaLoopTextConfig,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models import qwen3_5
from sglang.srt.models.sensenova_mhc_triton import fused_sinkhorn_2stream
from sglang.srt.models.sensenova_mhc_bmm_triton import mhc_bmm_2stream
from sglang.srt.models.sensenova_router_linear_triton import router_linear_8
from sglang.srt.models.sensenova_router_norm_triton import router_norm_linear_8


class SenseNovaMHCRouter(nn.Module):
    """Canonical FP32 router with log-space Sinkhorn and BF16 residual math."""

    def __init__(self, *, hidden_size: int, settings: dict) -> None:
        super().__init__()
        self.streams = settings["streams"]
        self.iterations = settings["iterations"]
        self.fixed_identity = settings["fixed_identity"]
        self.pre_scale = settings.get("pre_scale", 1.0)
        self._use_fused_sinkhorn = (
            os.environ.get("SENSENOVA_FUSED_SINKHORN", "0") == "1"
            and not self.fixed_identity
        )
        if self._use_fused_sinkhorn and self.streams != 2:
            raise ValueError("Fused Sinkhorn only supports streams=2")
        output_size = 2 * self.streams + (
            0 if self.fixed_identity else self.streams * self.streams
        )
        self.weight = nn.Parameter(
            torch.empty(output_size, self.streams * hidden_size, dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.empty(output_size, dtype=torch.float32))

    def forward(
        self,
        hidden_states: torch.Tensor,
        out_norm_weight: torch.Tensor | None = None,
        out_norm_eps: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        residual = hidden_states.unflatten(-1, (self.streams, -1))
        logits = router_norm_linear_8(hidden_states, self.weight, self.bias)
        pre = logits[..., : self.streams].sigmoid()
        post = 2 * logits[..., self.streams : 2 * self.streams].sigmoid()
        if self.fixed_identity:
            flat = hidden_states.float()
            mix = torch.eye(self.streams, device=flat.device, dtype=torch.float32)
            mix = mix.expand(*flat.shape[:-1], self.streams, self.streams)
        else:
            mix = logits[..., 2 * self.streams :].unflatten(
                -1, (self.streams, self.streams)
            )
            if self._use_fused_sinkhorn:
                mix = fused_sinkhorn_2stream(mix, iterations=self.iterations)
            else:
                for _ in range(self.iterations):
                    mix = mix - torch.logsumexp(mix, dim=-1, keepdim=True)
                    mix = mix - torch.logsumexp(mix, dim=-2, keepdim=True)
                mix = mix.exp()
        branch = mhc_bmm_2stream(pre.to(residual.dtype).unsqueeze(-2), residual).squeeze(-2)
        if self.pre_scale != 1.0:
            branch = branch * self.pre_scale
        # MHCState supplies the norm arguments; False leaves norm to the caller.
        return branch, mix, post, False

    @staticmethod
    def merge(
        branch: torch.Tensor,
        residual: torch.Tensor,
        mix: torch.Tensor,
        post: torch.Tensor,
    ) -> torch.Tensor:
        streams = post.shape[-1]
        residual = residual.unflatten(-1, (streams, -1))
        mixed = mhc_bmm_2stream(mix.to(residual.dtype), residual)
        update = post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)
        return (mixed + update).flatten(-2)



class SenseNovaLoopModel(qwen3_5.Qwen3_5ForCausalLM):
    """TP1-only integration preserving HCU native Qwen3.5 attention kernels."""

    def __init__(
        self,
        config: SenseNovaLoopTextConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        if quant_config is not None:
            raise NotImplementedError("First HCU port supports BF16 without quantization.")
        self.config = config
        self._debug_bypass_mhc = (
            os.environ.get(
                "SENSENOVA_DEBUG_BYPASS_MHC", "0"
            ) == "1"
        )
        if self._debug_bypass_mhc:
            print(
                "[SenseNova DEBUG] mHC BYPASS ENABLED",
                flush=True,
            )
        self.hidden_size = config.hidden_size
        self.pp_group = qwen3_5.get_pp_group()
        parallel = qwen3_5.get_parallel()
        if self.pp_group.world_size != 1 or parallel.attn_tp_size != 1:
            raise NotImplementedError("This diagnostic port requires PP=1, TP=1.")
        if qwen3_5.is_dp_attention_enabled():
            raise NotImplementedError("DP attention is not supported by this port.")

        self._streams = config.mhc["streams"] if config.mhc else 1
        self._weight_layer_indices = {
            physical_id: config.execution_plan.index(physical_id)
            for physical_id in range(config.physical_num_hidden_layers)
        }
        if len(config.execution_plan) != config.num_hidden_layers:
            raise ValueError("execution_plan length disagrees with num_hidden_layers")

        # The HCU 0.5.18 decoder explicitly accepts qwen3_5_text and
        # qwen3_5_moe_text. The SenseNova text config may use a distinct
        # model_type; a shallow config view makes the dense decoder compatible.
        # Keep self.config and checkpoint model metadata unchanged.
        decoder_config = copy.copy(config)
        if decoder_config.model_type not in ("qwen3_5_text", "qwen3_5_moe_text"):
            decoder_config.model_type = "qwen3_5_text"

        self.embed_tokens = qwen3_5.VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            enable_tp=True,
        )

        physical_layers = {}

        def get_layer(idx: int, prefix: str):
            layer_prefix = prefix
            physical_id = config.execution_plan[idx]
            kind = config.layers_block_type[idx]
            if kind not in qwen3_5.ALL_DECODER_LAYER_TYPES:
                raise ValueError(f"Unknown decoder type for visit {idx}: {kind}")

            in_mhc = (
                config.mhc is not None
                and config.mhc["start"] <= physical_id < config.mhc["end"]
            )

            if physical_id not in physical_layers:
                cls = qwen3_5.ALL_DECODER_LAYER_TYPES[kind]
                attention_name = (
                    "linear_attn" if kind == "linear_attention" else "self_attn"
                )
                layer = cls(
                    config=decoder_config,
                    layer_id=idx,
                    quant_config=None,
                    prefix=qwen3_5.add_prefix(attention_name, layer_prefix),
                    alt_stream=None,
                )
                if in_mhc:
                    layer.mhc_attn = SenseNovaMHCRouter(
                        hidden_size=config.hidden_size, settings=config.mhc
                    )
                    layer.mhc_ffn = SenseNovaMHCRouter(
                        hidden_size=config.hidden_size, settings=config.mhc
                    )
                physical_layers[physical_id] = layer
            else:
                base = physical_layers[physical_id]
                base_kind = (
                    "linear_attention"
                    if isinstance(base, qwen3_5.Qwen3_5LinearDecoderLayer)
                    else "attention"
                )
                if base_kind != kind:
                    raise ValueError(
                        f"Physical {physical_id}: incompatible visit kinds "
                        f"{base_kind} and {kind}"
                    )
                layer = self._new_visit(
                    base, execution_layer_id=idx,
                    is_linear_attention=(kind == "linear_attention"),
                )

            layer.starts_mhc = in_mhc and physical_id == config.mhc["start"]
            layer.ends_mhc = in_mhc and physical_id == config.mhc["end"] - 1
            layer.uses_mhc = in_mhc
            return layer

        self.layers, self._start_layer, self._end_layer = qwen3_5.make_layers(
            config.num_hidden_layers,
            get_layer,
            pp_rank=self.pp_group.rank_in_group,
            pp_size=self.pp_group.world_size,
            prefix=f"{prefix}.layers",
        )
        self.norm = qwen3_5.GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.layers_to_capture = []
        self.flashinfer_mnnvl_cutedsl_fusion = None

        # Detect accidental cache aliasing as early as possible.
        seen_cache = set()
        for visit, layer in enumerate(self.layers):
            if layer.layer_id != visit:
                raise RuntimeError(f"Wrong decoder layer ID at visit {visit}")
            cache_module = (
                layer.linear_attn.attn
                if isinstance(layer, qwen3_5.Qwen3_5LinearDecoderLayer)
                else layer.attn
            )
            if cache_module.layer_id != visit:
                raise RuntimeError(f"Wrong cache layer ID at visit {visit}")
            if id(cache_module) in seen_cache:
                raise RuntimeError(f"Attention cache object alias at visit {visit}")
            seen_cache.add(id(cache_module))

    @staticmethod
    def _new_visit(
        physical_layer: nn.Module,
        *,
        execution_layer_id: int,
        is_linear_attention: bool,
    ) -> nn.Module:
        """Share parameters, but not attention module identity or layer ID."""
        layer = copy.copy(physical_layer)
        layer._modules = layer._modules.copy()
        if is_linear_attention:
            layer.linear_attn = copy.copy(layer.linear_attn)
            layer.linear_attn._modules = layer.linear_attn._modules.copy()
            layer.linear_attn.layer_id = execution_layer_id
            layer.linear_attn.attn = copy.copy(layer.linear_attn.attn)
            layer.linear_attn.attn.layer_id = execution_layer_id
        else:
            layer.attn = copy.copy(layer.attn)
            layer.attn.layer_id = execution_layer_id
        layer.layer_id = execution_layer_id
        return layer

    @staticmethod
    def _fold_ordinary(hidden_states, residual):
        # TP=1: the HCU final norm's two-input contract folds these by addition.
        return hidden_states if residual is None else hidden_states + residual

    @staticmethod
    def _mhc_layer(layer, streams, positions, forward_batch):
        # Keep the exact router math and mixed-precision casts from the PR.
        # Each readout is followed by its own original GemmaRMSNorm.
        if streams.shape[0] == 0:
            return streams

        attn_input, mix, post, _ = layer.mhc_attn(streams)
        attn_input = layer.input_layernorm(attn_input)

        if isinstance(layer, qwen3_5.Qwen3_5LinearDecoderLayer):
            attn_output = layer.linear_attn(attn_input, forward_batch)
        else:
            attn_output = layer.self_attention(
                positions=positions,
                hidden_states=attn_input,
                forward_batch=forward_batch,
            )
        streams = layer.mhc_attn.merge(attn_output, streams, mix, post)

        mlp_input, mix, post, _ = layer.mhc_ffn(streams)
        mlp_input = layer.post_attention_layernorm(mlp_input)
        mlp_output = layer.mlp(mlp_input)
        return layer.mhc_ffn.merge(mlp_output, streams, mix, post)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_deepstack_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pp_proxy_tensors is not None:
            raise NotImplementedError("PP handoff is not supported.")
        if input_deepstack_embeds is not None and input_deepstack_embeds.numel():
            raise NotImplementedError("Vision/deepstack inputs are not supported.")
        if self.layers_to_capture:
            raise NotImplementedError("Auxiliary hidden-state capture is not supported.")

        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        residual = None
        in_mhc = False

        # SENSENOVA_TRACE_ENTRY_PROBE_V1
        if not getattr(self, "_trace_entry_logged", False):
            self._trace_entry_logged = True
            print(
                "[TRACE ENTRY]",
                "env=", os.environ.get("SENSENOVA_TRACE_PREFILL"),
                "mode=", str(forward_batch.forward_mode),
                "is_extend=", forward_batch.forward_mode.is_extend(),
                "input_ids_none=", input_ids is None,
                "done=", getattr(self, "_trace_prefill_done", False),
                flush=True,
            )

        # SENSENOVA_FIRST_TOKEN_TRACE_V1
        # SENSENOVA_MULTI_EXTEND_TRACE_V1
        # SENSENOVA_DECODE_TRACE_V1
        trace = (
            os.environ.get("SENSENOVA_TRACE_DECODE") == "1"
            and forward_batch.forward_mode.is_decode()
            and getattr(self, "_trace_decode_count", 0) < 24
        )
        trace_data = None
        if trace:
            self._trace_decode_count = (
                getattr(self, "_trace_decode_count", 0) + 1
            )
            trace_index = self._trace_decode_count
            print(
                "[TRACE CAPTURE START]",
                "index=", trace_index,
                "tokens=", hidden_states.shape[0],
                "input_ids_none=", input_ids is None,
                flush=True,
            )
            trace_data = {
                "input_ids": (
                    None if input_ids is None
                    else input_ids.detach().cpu().clone()
                ),
                "embedding": hidden_states[-1].detach().cpu().clone(),
                "layers": {},
            }

        for idx in range(self._start_layer, self._end_layer):
            layer = self.layers[idx]

            if self._debug_bypass_mhc:
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    forward_batch=forward_batch,
                )
                continue
            if layer.starts_mhc:
                if in_mhc:
                    raise RuntimeError(f"Nested mHC block at visit {idx}")
                hidden_states = self._fold_ordinary(hidden_states, residual)
                residual = None
                # Equivalent to the upstream hc_expand(x, n): replicate the
                # full vector into n streams, not repeat each element.
                hidden_states = hidden_states.repeat(1, self._streams)
                in_mhc = True

            if layer.uses_mhc:
                if not in_mhc:
                    raise RuntimeError(f"mHC without expansion at visit {idx}")
                hidden_states = self._mhc_layer(
                    layer, hidden_states, positions, forward_batch
                )
                if layer.ends_mhc:
                    # Upstream hc_contract: average the independent streams.
                    hidden_states = (
                        hidden_states.unflatten(-1, (self._streams, -1))
                        .mean(dim=-2)
                    )
                    in_mhc = False
            else:
                if in_mhc:
                    raise RuntimeError(f"Ordinary layer inside mHC block at {idx}")
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    forward_batch=forward_batch,
                )

            if trace:
                trace_data["layers"][idx] = {
                    "hidden": hidden_states[-1].detach().cpu().clone(),
                    "residual": (
                        None if residual is None
                        else residual[-1].detach().cpu().clone()
                    ),
                    "is_mhc": bool(layer.uses_mhc),
                }

        if in_mhc:
            raise RuntimeError("mHC block did not terminate")

        if hidden_states.shape[0] == 0:
            return hidden_states
        if residual is None:
            result = self.norm(hidden_states)
        else:
            result, _ = self.norm(hidden_states, residual)

        if trace:
            trace_data["final_norm"] = (
                result[-1].detach().cpu().clone()
            )
            out = (
                "/root/private_data/sensenova-port/logs/"
                f"sglang_trace_decode_{trace_index:02d}.pt"
            )
            torch.save(trace_data, out)
            print(
                "[SenseNova TRACE] SAVED:", out,
                flush=True,
            )

        return result


class SenseNovaLoopForConditionalGeneration(qwen3_5.Qwen3_5ForConditionalGeneration):
    def __init__(
        self,
        config: SenseNovaLoopConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            language_model_cls=SenseNovaLoopModel,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def execution_weights() -> Iterable[tuple[str, torch.Tensor]]:
            prefix = "model.language_model.layers."
            for name, weight in weights:
                if name == "model.language_model.loop_gate.logits":
                    continue
                if name.startswith(prefix):
                    physical_layer_id, suffix = name[len(prefix) :].split(".", 1)
                    execution_layer_id = self.model._weight_layer_indices[
                        int(physical_layer_id)
                    ]
                    name = f"{prefix}{execution_layer_id}.{suffix}"
                yield name, weight

        loaded = super().load_weights(execution_weights())

        # A model can load and emit text even when a subset of mHC routers
        # remains uninitialized. Fail before serving if critical router
        # parameters were not matched by the inherited Qwen3.5 loader.
        mhc = self.model.config.mhc
        if mhc is not None:
            required = {
                f"model.layers.{self.model._weight_layer_indices[physical]}.{router}.{param}"
                for physical in range(mhc["start"], mhc["end"])
                for router in ("mhc_attn", "mhc_ffn")
                for param in ("weight", "bias")
            }
            missing = sorted(required.difference(loaded))
            if missing:
                raise RuntimeError(
                    "Critical SenseNova mHC checkpoint tensors not loaded: "
                    + ", ".join(missing[:16])
                    + (" ..." if len(missing) > 16 else "")
                )
        return loaded


EntryClass = SenseNovaLoopForConditionalGeneration
