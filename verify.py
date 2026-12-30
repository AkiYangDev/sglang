import sys, torch, runpy
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, "test/registered/unit/layers/moe")
import test_mega_moe_deepgemm_api as api

case = api.TestDeepGemmMegaMoeApi()
sys.path.insert(0, "test/registered/unit/npu/moe")
import test_npu_topk as nt
from sglang.srt.hardware_backend.npu.moe.deepgemm import DeepGemmMegaMoE as D
from sglang.srt.hardware_backend.npu.moe import topk, mega_moe
from sglang.srt.layers.moe import mega_gate
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import get_forward


def combine(out, gu, down, buf, shared_routed_post_scale=1.0, **kw):
    out.copy_(
        (
            3.0 * buf.topk_weights.sum(1)[:, None] * shared_routed_post_scale + 7.0
        ).expand_as(out)
    )


for fused in (False, True):
    x = torch.ones((2, 256), dtype=torch.bfloat16)
    b = NS(
        topk_idx=torch.full((2, 2), -19, dtype=torch.long),
        topk_weights=torch.full((2, 2), -3.0),
    )
    x._mega_moe_input_in_buffer = (b, 2)
    provider = NS(
        ops=NS(fp8_fp4_mega_moe=combine),
        geometry={},
        capacity=4096,
        routed=(None, None),
        shared=(None, None),
        swiglu_limit=None,
        _registered_buffer=lambda **kw: b,
    )
    provider.route_slots = lambda *a: D.route_slots(provider, *a)
    moe = case._mega_gate_moe(fused)
    moe.routed_scaling_factor = 2.5
    moe._shared_expert_tp1 = True
    moe.n_shared_experts = 1
    moe.shared_experts = object()
    moe.experts.dispatcher = NS(fused_experts=provider)
    moe.experts.is_draft = False
    D.configure_layer(provider, moe)
    with (
        case._mega_gate_env(),
        patch.object(mega_gate, "is_npu", return_value=True),
        patch.object(mega_gate, "should_use_mega_gate", return_value=True),
        patch.object(moe.topk, "routing_inputs", return_value=(None, None)),
        get_forward().scoped(npu_moe_valid_topk_ids=False),
    ):
        routing = topk.try_mega_gate(moe, x, None, NS(forward_mode=ForwardMode.EXTEND))
        assert routing.topk_weights.data_ptr() == b.topk_weights.data_ptr()
        assert routing.topk_ids.data_ptr() == b.topk_idx.data_ptr()
        out = torch.empty_like(x)
        D._run_tile(provider, b, x, routing.topk_ids, routing.topk_weights, out)
        assert (out == 14.5).all(), out
        print(
            "integrated direct write scale",
            fused,
            "sum",
            b.topk_weights[0].sum().item(),
            "output",
            out[0, 0].item(),
        )
ids = torch.tensor([7, 7, 7])
with patch.object(
    torch.Tensor, "item", autospec=True, side_effect=[False, True]
) as call:
    for expected in [False, True]:
        if expected:
            ids[1] = 99
        with forward_context(
            ForwardContext(attn_backend=None, moe_num_token_non_padded=lambda: None)
        ):
            for layer in range(60):
                m = topk._visual_mask(3, ids, 99)
                assert (m is not None) == expected
    assert call.call_count == 2, call.call_count
    print("2 forwards, same tensor reused, 60 layers each, decisions", call.call_count)
