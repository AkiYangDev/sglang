"""Prepare and select the DeepGEMM POD Decode Combine workspaces."""

from collections import Counter
from typing import Any, NamedTuple

from sglang.srt.layers.dp_attention import get_dp_global_num_tokens


class DecodePodRoute(NamedTuple):
    buffer: Any
    backend: str
    log_launch: bool


_EP_SIZE = 64


def select_decode_pod_route(routes, rows, forward_mode):
    route = routes.get(rows)
    if route is None or not (
        forward_mode.is_decode_or_idle() or forward_mode.is_target_verify()
    ):
        return None
    counts = get_dp_global_num_tokens()
    # A Decode graph publishes the padded bucket on every rank. Eager steps
    # with unequal or unavailable EP-aligned counts all use the MTE buffer.
    if counts and len(counts) == _EP_SIZE and counts.count(rows) == _EP_SIZE:
        return route
    return None


def prepare_decode_pod(model, device, topology):
    """Allocate in model order, before graph warmup or the first writer."""
    from sglang.srt.hardware_backend.npu.moe.mega_moe import (
        prepare_deepgemm_pod_workspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.moe_ep_group.world_size != _EP_SIZE:
        return
    if not isinstance(topology, dict):
        raise ValueError(
            "DeepGEMM POD topology must contain rank_hosts and union_port_ids"
        )
    rank_hosts = topology.get("rank_hosts")
    union_port_ids = topology.get("union_port_ids")
    for name, mapping in (
        ("rank_hosts", rank_hosts),
        ("union_port_ids", union_port_ids),
    ):
        if (
            not isinstance(mapping, list)
            or len(mapping) != _EP_SIZE
            or any(type(item) is not int or not 0 <= item < 2**32 for item in mapping)
            or sorted(Counter(mapping).values()) != [8] * 8
        ):
            raise ValueError(
                f"DeepGEMM POD {name} requires eight groups of eight EP ranks"
            )
    if any(len(set(union_port_ids[i : i + 8])) != 1 for i in range(0, _EP_SIZE, 8)):
        raise ValueError(
            "DeepGEMM POD V5 requires contiguous groups of eight Union ranks"
        )

    prepared = {}
    for moe in model.modules():
        if not getattr(moe, "_fuse_ascend_shared_expert", False):
            continue
        experts = moe.experts
        dispatcher = experts.dispatcher
        if (
            not isinstance(dispatcher, AscendOpsDispatcher)
            or dispatcher.moe_ascend_ops_config.fused_op_provider != "deepgemm"
            or dispatcher.moe_ascend_ops_config.decode != "fused_op"
            or parallel.attn_dp_size != dispatcher.ep_size
            or parallel.attn_tp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dp_rank != dispatcher.ep_rank
        ):
            continue

        config = experts.moe_runner_config
        group = dispatcher._fused_group
        geometry = (
            config.num_experts,
            config.top_k,
            config.hidden_size,
            config.intermediate_size_per_partition,
        )
        capacity = dispatcher._fused_buffer_capacity
        decode_capacity = dispatcher._fused_decode_capacity
        key = (group, geometry, capacity, decode_capacity)
        if key not in prepared:
            if geometry != (384, 6, 5120, 2304):
                continue
            try:
                from deep_gemm.mega.pod_union_policy import (
                    select_pod_union_flash_policy,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "DeepGEMM POD Decode requires the DeepGEMM-Ascend build "
                    "documented in 3rdparty/ascend/deepgemm/README.md"
                ) from exc

            policies = {}
            for rows in (32, 64, 128, 256, 512, 1024):
                if rows > min(capacity, decode_capacity):
                    continue
                policy = select_pod_union_flash_policy(
                    rows,
                    ep=_EP_SIZE,
                    local_ranks=8,
                    hidden=config.hidden_size,
                    intermediate_hidden=config.intermediate_size_per_partition,
                    experts=config.num_experts,
                    topk=config.top_k,
                    shared=1,
                    low_latency=True,
                )
                if policy.combine_urma:
                    policies[rows] = policy
            prepared[key] = (
                prepare_deepgemm_pod_workspace(
                    group,
                    device,
                    config,
                    capacity,
                    policies,
                    rank_hosts,
                    union_port_ids,
                )
                if policies
                else (None, {})
            )
        base, routes = prepared[key]
        if routes:
            dispatcher._mega_moe_symm_buffer = base
            dispatcher._deepgemm_pod_routes = routes
