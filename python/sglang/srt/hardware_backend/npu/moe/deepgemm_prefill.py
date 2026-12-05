# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend weight packing and execution for FP4 Prefill."""

from __future__ import annotations

import logging
from functools import lru_cache
from inspect import signature
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer, get_parallel


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


@lru_cache(maxsize=1)
def get_deepgemm_ascend():
    """Resolve the optional Ascend provider only when it is requested."""
    try:
        import deep_gemm
        from deep_gemm.mega import inference
    except ImportError as exc:
        raise RuntimeError("Install DeepGEMM-Ascend for AscendOps DeepGEMM") from exc
    if (
        getattr(deep_gemm, "SymmBuffer", None)
        is not getattr(inference, "SymmBuffer", None)
        or not callable(getattr(deep_gemm, "SymmBuffer", None))
        or not callable(getattr(deep_gemm, "transform_weights_for_mega_moe", None))
        or not callable(getattr(deep_gemm, "fp8_fp4_mega_moe", None))
    ):
        raise RuntimeError("The installed DeepGEMM lacks the Ascend MegaMoE API")
    return deep_gemm


def _expert_pair(
    layer: torch.nn.Module, prefix: str
) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    return getattr(layer, f"{prefix}_weight"), getattr(
        layer, f"{prefix}_weight_scale_inv"
    )


@lru_cache(maxsize=1)
def require_deepgemm_shared_expert() -> None:
    provider = get_deepgemm_ascend()
    features = ["shared_routed_post_scale"]
    if envs.SGLANG_NPU_PREFILL_MOE_DISTINCT_SHARED_INPUT.get():
        features.append("shared_input")
    extension = getattr(getattr(provider, "_C", None), "fp8_fp4_mega_moe", None)
    parameters = signature(provider.fp8_fp4_mega_moe).parameters
    binding_doc = getattr(extension, "__doc__", None) or ""
    for feature in features:
        if feature not in parameters or feature not in binding_doc:
            raise RuntimeError(f"DeepGEMM shared expert requires a build with {feature}")


class PackedSharedExpert(NamedTuple):
    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]
    routed_post_scale: float


def pack_shared_weights(shared, routed_post_scale: float) -> PackedSharedExpert:
    """Pack replicated MXFP8 shared weights without changing checkpoint scales."""

    def pair(linear):
        weight, scales = linear.weight.detach(), linear.weight_scale_inv.detach()
        if (
            weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or weight.size(0) % 64
            or scales.shape != (weight.size(0) // 64, weight.size(1), 2)
            or scales.element_size() != 1
            or scales.device != weight.device
            or linear.bias is not None
        ):
            raise ValueError(
                "Expected bias-free MXFP8 shared weights with paired E8M0 scales"
            )
        k, n = weight.shape
        return (
            weight.T.contiguous(),
            scales.transpose(0, 1).contiguous().view(torch.int16).reshape(n, k // 64),
        )

    gate_up, down = get_deepgemm_ascend().transform_weights_for_mega_moe(
        pair(shared.gate_up_proj), pair(shared.down_proj)
    )
    return PackedSharedExpert(gate_up, down, routed_post_scale)


def prepare_deepgemm_prefill_weights(layer: torch.nn.Module, *, up_first: bool) -> None:
    """Pack checkpoint bytes directly, without retaining a second weight layout."""
    if up_first:
        raise ValueError("DeepGEMM Prefill requires gate-first FP4 checkpoint weights")
    if getattr(layer, "_deepgemm_prefill_weights_ready", False):
        raise RuntimeError("DeepGEMM Prefill weights can only be packed once")
    gate_up = _expert_pair(layer, "w13")
    down = _expert_pair(layer, "w2")
    for weight, scale in (gate_up, down):
        if (
            weight.ndim != 3
            or weight.dtype != torch.uint8
            or scale.dtype != torch.uint8
            or weight.device != scale.device
            or scale.shape[:-1] != weight.shape[:-1]
            or weight.shape[-1] != scale.shape[-1] * 16
            or scale.shape[-1] % 2
        ):
            raise ValueError("Invalid packed FP4 weights or block-32 E8M0 scales")

    def as_vendor_pair(pair):
        weight, scale = pair
        return (
            weight.detach().contiguous().view(torch.int8),
            scale.detach().contiguous().view(torch.int16),
        )

    l1, l2 = get_deepgemm_ascend().transform_weights_for_mega_moe(
        as_vendor_pair(gate_up), as_vendor_pair(down)
    )
    for original, packed in ((gate_up, l1), (down, l2)):
        for param, tensor in zip(original, packed, strict=True):
            param.data = tensor
    layer._deepgemm_prefill_weights_ready = True
    layer._derived_weight_cache_error = (
        "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
        "Restart the Prefill worker to load a different checkpoint."
    )


def _execute_deepgemm_tile(x, output, topk_ids, topk_weights, config, state, sym_buffer):
    rows = x.shape[0]
    weights_in_buffer = False
    if rows:
        x = x.contiguous()
        quant, scales = torch.ops.npu.npu_dynamic_mx_quant(
            x,
            axis=1,
            round_mode="rint",
            dst_type=torch.float8_e4m3fn,
            block_size=32,
            scale_alg=1 if state.match_native_scale else None,
        )
        sym_buffer.x[:rows].copy_(quant)
        scale_dst = sym_buffer.x_sf[:rows]
        scale_dst.copy_(scales.contiguous().view(scale_dst.dtype).view_as(scale_dst))
        # MegaGate may already have written these rows in place.
        if topk_ids.data_ptr() != sym_buffer.topk_idx.data_ptr():
            sym_buffer.topk_idx[:rows].copy_(topk_ids)
        weights_in_buffer = (
            topk_weights.data_ptr() == sym_buffer.topk_weights.data_ptr()
        )
        if not weights_in_buffer:
            sym_buffer.topk_weights[:rows].copy_(topk_weights)
    else:
        # A rank with no local tokens must still serve remote expert traffic.
        sym_buffer.x[:1].zero_()
        sym_buffer.x_sf[:1].zero_()
        sym_buffer.topk_idx[:1].fill_(-1)
        sym_buffer.topk_weights[:1].zero_()

    shared = getattr(config.layer, "_ascend_shared_weights", None)
    shared_args = {}
    if shared is not None:
        shared_args = {
            "shared_l1_weights": shared.gate_up,
            "shared_l2_weights": shared.down,
            # Use unit post-scale only when MegaGate already scaled the weights.
            "shared_routed_post_scale": (
                1.0
                if weights_in_buffer and not envs.SGLANG_NPU_MEGAGATE_LATE_ROUTED_SCALE.get()
                else shared.routed_post_scale
            ),
        }
    if (
        rows
        and shared is not None
        and envs.SGLANG_NPU_PREFILL_MOE_DISTINCT_SHARED_INPUT.get()
    ):
        # Native weight-only experts use the floor policy above. The native
        # standalone shared MXFP8 Linear1 uses the default activation policy.
        q_shared, sf_shared = torch.ops.npu.npu_dynamic_mx_quant(
            x,
            axis=1,
            round_mode="rint",
            dst_type=torch.float8_e4m3fn,
            block_size=32,
            scale_alg=0,
        )
        # The vendor ABI packs consecutive pairs of E8M0 scales into int16.
        shared_args["shared_input"] = (
            q_shared,
            sf_shared.contiguous().view(torch.int16).view(rows, -1),
        )
    get_deepgemm_ascend().fp8_fp4_mega_moe(
        output,
        _expert_pair(config.layer, "w13"),
        _expert_pair(config.layer, "w2"),
        sym_buffer,
        activation_clamp=config.swiglu_limit,
        low_latency=getattr(state, "low_latency", False),
        **shared_args,
    )


def _get_second_prefill_buffer(primary):
    # The vendor keeps a registered allocation alive until process exit.
    # All layers sharing the primary must share the same second allocation.
    buffers = get_buffer("ascend_ops_deepgemm_second_prefill_buffer", dict)
    secondary = buffers.get(primary)
    if secondary is None:
        secondary = get_deepgemm_ascend().SymmBuffer(
            group=primary.group,
            num_experts=primary.num_experts,
            num_max_tokens_per_rank=primary.num_max_tokens_per_rank,
            num_topk=primary.num_topk,
            hidden=primary.hidden,
            intermediate_hidden=primary.intermediate_hidden,
            num_shared_experts=primary.num_shared_experts,
        )
        primary_start = primary.buffer.data_ptr()
        secondary_start = secondary.buffer.data_ptr()
        if (
            primary_start < secondary_start + secondary.num_bytes
            and secondary_start < primary_start + primary.num_bytes
        ):
            raise RuntimeError("DeepGEMM Prefill workspaces overlap")
        buffers[primary] = secondary
        logger.info(
            "DeepGEMM Prefill has two independent workspaces of %d and %d bytes",
            primary.num_bytes,
            secondary.num_bytes,
        )
    return secondary


def run_deepgemm_prefill(
    x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState, sym_buffer
) -> torch.Tensor:
    rows = x.shape[0]
    if x.dtype != torch.bfloat16 or x.shape != (rows, config.hidden_size):
        raise ValueError("DeepGEMM Prefill requires token-major BF16 activations")
    output = x.new_empty((max(rows, 1), config.hidden_size))
    if state.tile_count == 1:
        _execute_deepgemm_tile(
            x, output, state.topk_ids, state.topk_weights, config, state, sym_buffer
        )
        return output[:rows]

    tile_rows = state.buffer_capacity
    if getattr(config.layer, "layer_id", None) == 0 and not getattr(
        config.layer, "_logged_dg_prefill_tiles", False
    ):
        logger.info(
            "DeepGEMM fused Prefill: %d local rows in %d EP tiles of at most %d",
            rows,
            state.tile_count,
            tile_rows,
        )
        config.layer._logged_dg_prefill_tiles = True

    host_group = get_parallel().tp_group.cpu_group
    stream = torch.npu.current_stream(x.device)
    buffers = (sym_buffer,)
    if envs.SGLANG_NPU_PREFILL_MOE_DEEPGEMM_DOUBLE_BUFFER.get():
        buffers += (_get_second_prefill_buffer(sym_buffer),)
    buffer_count = len(buffers)
    for tile_index in range(state.tile_count):
        buffer_index = tile_index % buffer_count
        part = slice(tile_index * tile_rows, (tile_index + 1) * tile_rows)
        local = x[part]
        # An empty local tile still participates in EP and needs a valid output pointer.
        tile_output = (
            output[part] if local.shape[0] else x.new_empty((1, config.hidden_size))
        )
        _execute_deepgemm_tile(
            local,
            tile_output,
            state.topk_ids[part],
            state.topk_weights[part],
            config,
            state,
            buffers[buffer_index],
        )
        # Wait for local NPU work, then for every EP peer. The next launch may
        # reuse a workspace, and the final tile must leave both ready for the next layer.
        if buffer_index == buffer_count - 1 or tile_index == state.tile_count - 1:
            stream.synchronize()
            dist.barrier(group=host_group)
    return output[:rows]
