import sys
from types import SimpleNamespace as NS
import torch, torch_npu, deep_gemm
from sglang.srt.layers.moe import mega_gate
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.hardware_backend.npu.moe import topk
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.environ import envs
from contextlib import nullcontext

print("device", torch.npu.get_device_properties(0).cube_core_num, deep_gemm.__version__)
topk.get_exec = lambda: NS(moe=NS(expert_distribution_recorder_mode=None))
mega_gate.get_parallel = lambda: NS(moe_ep_rank=0)
mega_gate.get_forward = lambda: NS(sp_active=False)
dev = "npu:0"
k = 6
n = 384
bias = torch.arange(n, 0, -1, device=dev, dtype=torch.float32) / n
vl = bias.flip(0).contiguous()
cfg = TopKConfig(
    top_k=k,
    scoring_func="sqrtsoftplus",
    correction_bias=bias,
    allow_routed_experts_capture=False,
    routed_scaling_factor=1.5,
    apply_routed_scaling_factor_on_output=True,
)
w = torch.zeros(n, 5120, device=dev, dtype=torch.bfloat16)
dispatcher = NS(fused_experts=None, ep_rank=127, num_local_experts=3, num_experts=n)
moe = NS(
    mega_gate_supported=True,
    is_hash=False,
    topk=NS(topk_config=cfg, routing_inputs=lambda: (bound, None)),
    layer_id=0,
    gate=NS(e_score_correction_bias_vl=vl, e_score_correction_bias=bias, weight=w),
    config=NS(image_token_id=1, num_experts_per_tok=k),
    routed_scaling_factor=1.5,
    routed_scaling_factor_fused_in_topk=True,
    experts=NS(dispatcher=dispatcher),
)
assert topk.supports_mega_gate()
assert envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get() == 8192
for rows in (2048, 2049, 8192, 8193):
    h = torch.ones(rows, 5120, device=dev, dtype=torch.bfloat16)
    ids = torch.arange(rows, device=dev) % 2
    bound = torch.tensor([rows - 2], device=dev, dtype=torch.int32)
    logits = h @ w.T
    for mm, graph in ((False, False), (True, False), (False, True)):
        fb = NS(forward_mode=ForwardMode.EXTEND, contains_mm_inputs=lambda: mm)
        with prefill_graph_scope(full_graph=False) if graph else nullcontext():
            regular = (
                topk.fused_topk_npu(
                    h,
                    logits,
                    cfg,
                    num_token_non_padded=bound,
                    layer_id=0,
                    image_inputs=(ids, 1, vl),
                )
                if sys.argv[1] == "full"
                else None
            )
            fused = topk.try_mega_gate(moe, h, ids, fb)
        assert (fused is not None) == (rows <= 8192)
        if regular is None:
            if fused is not None:
                assert fused.topk_ids[:2].tolist() == [
                    list(range(6)),
                    list(range(383, 377, -1)),
                ]
                assert fused.topk_ids[-1].tolist() == [381, 382, 383, 0, 1, 2]
            continue
        assert regular.topk_ids[:2].tolist() == [
            list(range(6)),
            list(range(383, 377, -1)),
        ]
        assert not regular.topk_weights[-2:].count_nonzero().item()
        if fused is not None:
            assert torch.equal(regular.topk_ids[:-2], fused.topk_ids[:-2])
            assert fused.topk_ids[-1].tolist() == [381, 382, 383, 0, 1, 2]
            torch.testing.assert_close(
                regular.topk_weights.cpu(),
                fused.topk_weights.cpu(),
                atol=1e-5,
                rtol=1e-5,
            )
        print(rows, mm, graph, "fused", fused is not None, "OK")
print("DEVICE_BOUNDARY_PASS")

if sys.argv[1] != "gate-pr":
    rows = 8
    bound = torch.tensor([6], device=dev, dtype=torch.int32)
    h = h[:rows]
    ids = ids[:rows]
    fb = NS(forward_mode=ForwardMode.EXTEND)
    moe.experts.is_draft = False
    slot_ids = torch.empty((rows, k), device=dev, dtype=torch.int64)
    slot_w = torch.empty_like(slot_ids, dtype=torch.float32)
    ref = topk.try_mega_gate(moe, h, ids, fb)
    mega_gate.get_exec = topk.get_exec
    dispatcher.fused_experts = NS(route_slots=lambda draft, r: (slot_ids, slot_w))
    direct = topk.try_mega_gate(moe, h, ids, fb)
    assert (
        direct.topk_ids.data_ptr() == slot_ids.data_ptr()
        and direct.topk_weights.data_ptr() == slot_w.data_ptr()
    )
    assert torch.equal(slot_ids[:6], ref.topk_ids[:6])
    assert (slot_ids[6:] == -1).all().item()
    torch.testing.assert_close(slot_w.cpu(), ref.topk_weights.cpu())
    for fused_scale in (False, True):
        moe.routed_scaling_factor_fused_in_topk = fused_scale
        moe.routed_scaling_factor = 2.5
        direct = topk.try_mega_gate(moe, h, ids, fb)
        assert direct.topk_weights.data_ptr() == slot_w.data_ptr()
        total = slot_w[:6].float().sum(1)
        torch.testing.assert_close(
            total.cpu(),
            torch.full((6,), 2.5 if fused_scale else 1.0),
            atol=1e-5,
            rtol=1e-5,
        )
        print("DIRECT_SCALE", fused_scale, total[0].item())
    moe.routed_scaling_factor = 1.5
    perm = torch.arange(n - 1, -1, -1, dtype=torch.int32, device=dev)
    info = NS(
        ep_dispatch_algorithm="static",
        mega_gate_maps=None,
        partial_logical_to_rank_dispatch_physical_map=perm,
    )
    moe.topk.routing_inputs = lambda: (bound, info)
    direct = topk.try_mega_gate(moe, h, ids, fb)
    assert direct.topk_ids.data_ptr() == slot_ids.data_ptr()
    assert torch.equal(slot_ids[:6], perm[ref.topk_ids[:6].long()])
    info.ep_dispatch_algorithm = "dynamic"
    assert mega_gate._npu_route_slots(moe, rows, info) is None
    mega_gate.get_exec = lambda: NS(moe=NS(expert_distribution_recorder_mode="stat"))
    assert mega_gate._npu_route_slots(moe, rows, None) is None
    print("ROUTE_SLOT_PASS", sys.argv[1])


if sys.argv[1] == "full":
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )
    from unittest.mock import patch
    from sglang.srt.hardware_backend.npu.moe import mega_moe as mm

    with patch.object(topk, "moe_gating_top_k", wraps=topk.moe_gating_top_k) as op:
        ids = torch.zeros(8, device=dev, dtype=torch.int64)
        for mixed in [False, True]:
            if mixed:
                ids[1] = 1
            with forward_context(
                ForwardContext(
                    attn_backend=None, moe_num_token_non_padded=lambda: bound
                )
            ):
                for _ in range(3):
                    o = topk.fused_topk_npu(
                        h,
                        logits[:8],
                        cfg,
                        num_token_non_padded=bound,
                        layer_id=0,
                        image_inputs=(ids, 1, vl),
                    )
                assert o.topk_ids[0].tolist() == list(range(6))
                assert o.topk_ids[1].tolist() == (
                    list(range(383, 377, -1)) if mixed else list(range(6))
                )
                assert op.call_count == (9 if mixed else 3)
                print("VISUAL_CALLS", mixed, op.call_count)
    st = NS(
        topk_ids=o.topk_ids,
        topk_weights=o.topk_weights,
        buffer_capacity=8,
        padding_expert_start=381,
    )
    fast = mm._prepare_inputs_fast(
        h,
        st,
        is_arch35=True,
        compact_index=False,
        num_experts=384,
        num_token_non_padded=bound,
    )
    assert fast[1][-1].tolist() == [381, 382, 383, 0, 1, 2]
    assert torch.equal(fast[1][:6], o.topk_ids[:6])
    assert not fast[0][6:].count_nonzero().item()
    print("DEVICE_VISUAL_PADDING_PASS")
