# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend weight packing and execution for routed FP4 Prefill."""

from __future__ import annotations

from functools import lru_cache
from inspect import signature
from typing import TYPE_CHECKING, NamedTuple

import torch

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


@lru_cache(maxsize=1)
def require_deepgemm_prefill_fusions() -> None:
    """Check the required Python and extension APIs before loading weights."""
    provider = get_deepgemm_ascend()
    extension = getattr(provider, "_C", None)
    moe = getattr(extension, "fp8_fp4_mega_moe", None)
    gate = getattr(provider, "bf16_mega_gate", None)
    try:
        shared_scale = (
            "shared_routed_post_scale"
            in signature(provider.fp8_fp4_mega_moe).parameters
        )
    except (TypeError, ValueError):
        shared_scale = False
    if (
        not shared_scale
        or not callable(moe)
        or "shared_routed_post_scale" not in (getattr(moe, "__doc__", None) or "")
        or not callable(gate)
        or "router_logits" not in (getattr(gate, "__doc__", None) or "")
    ):
        raise RuntimeError(
            "DeepGEMM Prefill requires the Shared Expert and MegaGate build. "
            "Rebuild DeepGEMM-Ascend using 3rdparty/ascend/deepgemm/README.md."
        )


def _expert_pair(
    layer: torch.nn.Module, prefix: str
) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    return getattr(layer, f"{prefix}_weight"), getattr(
        layer, f"{prefix}_weight_scale_inv"
    )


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


class PackedSharedExpert(NamedTuple):
    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]
    routed_post_scale: float


def pack_shared_weights(shared, routed_post_scale: float) -> PackedSharedExpert:
    """Convert the NPU linear layout [K,N] with paired E8M0 scales to MegaMoE."""

    def pair(linear):
        weight, scales = linear.weight.detach(), linear.weight_scale_inv.detach()
        k, n = weight.shape
        if (
            weight.dtype != torch.float8_e4m3fn
            or k % 64
            or scales.shape != (k // 64, n, 2)
            or scales.element_size() != 1
            or linear.bias is not None
        ):
            raise ValueError(
                "Expected replicated MXFP8 shared weights with paired E8M0 scales"
            )
        return (
            weight.T.contiguous(),
            scales.transpose(0, 1).contiguous().view(torch.int16).reshape(n, k // 64),
        )

    gate_up, down = get_deepgemm_ascend().transform_weights_for_mega_moe(
        pair(shared.gate_up_proj), pair(shared.down_proj)
    )
    return PackedSharedExpert(gate_up, down, routed_post_scale)


def prefill_mega_gate(mlp, x, input_ids, router_logits):
    """Score native BF16 logits and write logical-to-physical routes into the EP buffer."""
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        routing_simulation_enabled,
    )
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    dispatcher = mlp.experts.dispatcher
    buf = dispatcher._mega_moe_symm_buffer
    # The first ordinary dispatch allocates the EP group's buffer collectively,
    # including ranks with no local rows. Keep the original capture/simulation hooks.
    if (
        buf is None
        or router_logits.dtype != torch.bfloat16
        or routing_simulation_enabled()
        or get_global_experts_capturer() is not None
    ):
        return None
    rows = x.size(0)
    if rows > buf.num_max_tokens_per_rank:
        raise ValueError("MegaGate input exceeds the registered EP buffer")
    mapping = get_global_expert_location_metadata()
    kwargs = {}
    if mapping is not None:
        maps, counts = mapping.mega_gate_maps("static")
        kwargs.update(
            to_physical_map=maps[mlp.layer_id], logical_count=counts[mlp.layer_id]
        )
    if mlp.is_hash:
        if input_ids is None or input_ids.numel() != rows:
            raise ValueError(
                "MegaGate hash routing requires one original token ID per row"
            )
        # The mask stays read-only across layers and batch sizes sharing this buffer.
        fixed_rows = getattr(buf, "_sglang_fixed_routing_rows", None)
        if fixed_rows is None:
            fixed_rows = torch.ones(
                buf.num_max_tokens_per_rank, device=x.device, dtype=torch.bool
            )
            buf._sglang_fixed_routing_rows = fixed_rows
        kwargs.update(
            unmapped_topk_idx=mlp.topk.tid2eid[input_ids.reshape(-1)].long(),
            fix_routing_mask=fixed_rows[:rows],
        )
    ids, weights = buf.topk_idx[:rows], buf.topk_weights[:rows]
    bias = mlp.gate.e_score_correction_bias
    provider = get_deepgemm_ascend()
    provider.bf16_mega_gate(
        x,
        mlp.gate.weight,
        num_topk=mlp.top_k,
        use_shared_as_routed=False,
        num_shared_experts=0,
        ep_rank=dispatcher._fused_group.rank(),
        routed_scaling_factor=mlp.routed_scaling_factor
        if mlp.routed_scaling_factor_fused_in_topk
        else 1.0,
        scoring_func="sqrtsoftplus",
        router_logits=router_logits,
        bias=bias.float() if bias is not None else None,
        out=(ids, weights),
        **kwargs,
    )
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=ids)
    return StandardTopKOutput(weights, ids, None)


def run_deepgemm_prefill(
    x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState, sym_buffer
) -> torch.Tensor:
    rows = x.shape[0]
    if x.dtype != torch.bfloat16 or x.shape != (rows, config.hidden_size):
        raise ValueError("DeepGEMM Prefill requires token-major BF16 activations")
    if rows:
        quant, scales = torch.ops.npu.npu_dynamic_mx_quant(
            x.contiguous(),
            axis=1,
            round_mode="rint",
            dst_type=torch.float8_e4m3fn,
            block_size=32,
            scale_alg=None,
        )
        sym_buffer.x[:rows].copy_(quant)
        scale_dst = sym_buffer.x_sf[:rows]
        scale_dst.copy_(scales.contiguous().view(scale_dst.dtype).view_as(scale_dst))
        if state.topk_ids.data_ptr() != sym_buffer.topk_idx.data_ptr():
            sym_buffer.topk_idx[:rows].copy_(state.topk_ids)
        if state.topk_weights.data_ptr() != sym_buffer.topk_weights.data_ptr():
            sym_buffer.topk_weights[:rows].copy_(state.topk_weights)
    else:
        # A rank with no local tokens must still serve remote expert traffic.
        sym_buffer.x[:1].zero_()
        sym_buffer.x_sf[:1].zero_()
        sym_buffer.topk_idx[:1].fill_(-1)
        sym_buffer.topk_weights[:1].zero_()

    output = x.new_empty((max(rows, 1), config.hidden_size))
    shared = getattr(config.layer, "_ascend_shared_weights", None)
    shared_args = (
        {
            "shared_l1_weights": shared.gate_up,
            "shared_l2_weights": shared.down,
            "shared_routed_post_scale": shared.routed_post_scale,
        }
        if shared is not None
        else {}
    )
    get_deepgemm_ascend().fp8_fp4_mega_moe(
        output,
        _expert_pair(config.layer, "w13"),
        _expert_pair(config.layer, "w2"),
        sym_buffer,
        **shared_args,
        activation_clamp=config.swiglu_limit,
        low_latency=getattr(state, "low_latency", False),
    )
    return output[:rows]
