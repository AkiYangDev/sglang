"""Prepare and select the DeepGEMM POD Decode Combine workspaces."""

from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from sglang.srt.layers.dp_attention import get_uniform_dp_token_rows

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_mode import ForwardMode

PodBackend = Literal["v0", "v5"]


class DecodePodRoute(NamedTuple):
    buffer: Any
    backend: PodBackend
    log_launch: bool


_HOST_RANKS = 8
_LL_MAX_ROWS = 4096


def select_decode_pod_route(
    routes: dict[int, DecodePodRoute],
    rows: int,
    forward_mode: "ForwardMode",
    ep_size: int,
) -> DecodePodRoute | None:
    route = routes.get(rows)
    if route is None or not (
        forward_mode.is_decode_or_idle() or forward_mode.is_target_verify()
    ):
        return None
    # A Decode graph publishes the padded bucket on every rank. Eager steps
    # with unequal or unavailable EP-aligned counts all use the MTE buffer.
    return route if get_uniform_dp_token_rows(ep_size) == rows else None


def _parse_ep32_routes(routes: object) -> dict[int, PodBackend]:
    if not isinstance(routes, dict):
        raise ValueError("DeepGEMM POD ep32_routes must map row counts to v0 or v5")
    result = {}
    for key, backend in routes.items():
        try:
            rows = int(key)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid DeepGEMM POD EP32 row count {key!r}") from exc
        if str(rows) != key or not 1 <= rows <= _LL_MAX_ROWS:
            raise ValueError(f"Invalid DeepGEMM POD EP32 row count {key!r}")
        if backend not in ("v0", "v5"):
            raise ValueError(f"Invalid DeepGEMM POD EP32 backend for {rows} rows")
        result[rows] = backend
    return result


def _check_topology_mapping(mapping: object, ep_size: int, name: str) -> None:
    num_hosts = ep_size // _HOST_RANKS
    if (
        not isinstance(mapping, list)
        or len(mapping) != ep_size
        or any(type(item) is not int or not 0 <= item < 2**32 for item in mapping)
        or sorted(Counter(mapping).values()) != [_HOST_RANKS] * num_hosts
    ):
        raise ValueError(
            f"DeepGEMM POD {name} requires {num_hosts} groups of {_HOST_RANKS} EP ranks"
        )


def prepare_decode_pod(model, device, topology):
    """Allocate in model order, before graph warmup or the first writer."""
    from sglang.srt.hardware_backend.npu.moe.mega_moe import (
        prepare_deepgemm_pod_workspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ep_size = parallel.moe_ep_group.world_size
    if ep_size not in (32, 64):
        return
    if not isinstance(topology, dict):
        raise ValueError(
            "DeepGEMM POD topology must contain rank_hosts and union_port_ids"
        )
    ep32_routes = (
        _parse_ep32_routes(topology.get("ep32_routes", {})) if ep_size == 32 else {}
    )
    if ep_size == 32 and not ep32_routes:
        return

    rank_hosts = topology.get("rank_hosts")
    union_port_ids = topology.get("union_port_ids")
    _check_topology_mapping(rank_hosts, ep_size, "rank_hosts")
    if ep_size == 64 or "v5" in ep32_routes.values():
        _check_topology_mapping(union_port_ids, ep_size, "union_port_ids")
        if any(
            len(set(union_port_ids[i : i + _HOST_RANKS])) != 1
            for i in range(0, ep_size, _HOST_RANKS)
        ):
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
            or parallel.attn_dp_size != ep_size
            or dispatcher.ep_size != ep_size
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
            max_rows = min(capacity, decode_capacity, _LL_MAX_ROWS)
            if ep_size == 32:
                policies = {
                    rows: backend
                    for rows, backend in ep32_routes.items()
                    if rows <= max_rows
                }
            else:
                policies = _ep64_routes(config, max_rows)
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


def _ep64_routes(config, max_rows):
    try:
        from deep_gemm.mega.pod_union_policy import select_pod_union_flash_policy
    except ImportError as exc:
        raise RuntimeError(
            "DeepGEMM POD Decode requires the DeepGEMM-Ascend build "
            "documented in 3rdparty/ascend/deepgemm/README.md"
        ) from exc

    routes = {}
    for rows in (32, 64, 128, 256, 512, 1024):
        if rows > max_rows:
            continue
        policy = select_pod_union_flash_policy(
            rows,
            ep=64,
            local_ranks=_HOST_RANKS,
            hidden=config.hidden_size,
            intermediate_hidden=config.intermediate_size_per_partition,
            experts=config.num_experts,
            topk=config.top_k,
            shared=1,
            low_latency=True,
        )
        if policy.combine_urma:
            routes[rows] = policy.backend
    return routes
