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
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.hardware_backend.npu.moe import mega_moe as mm
import time, statistics

rows = 128
ids = torch.zeros(rows, device=dev, dtype=torch.int64)
h = torch.ones(rows, 5120, device=dev, dtype=torch.bfloat16)
bound = torch.tensor([rows - 2], device=dev, dtype=torch.int32)
logits = h @ w.T


def ctx():
    return forward_context(
        ForwardContext(attn_backend=None, moe_num_token_non_padded=lambda: bound)
    )


def run():
    return topk.fused_topk_npu(
        h,
        logits,
        cfg,
        num_token_non_padded=bound,
        layer_id=0,
        image_inputs=(ids, 1, vl),
    )


def graph_body():
    o = run()
    st = NS(
        topk_ids=o.topk_ids,
        topk_weights=o.topk_weights,
        buffer_capacity=rows,
        padding_expert_start=381,
    )
    return mm._prepare_inputs_fast(
        h,
        st,
        is_arch35=True,
        compact_index=False,
        num_experts=384,
        num_token_non_padded=bound,
    )


stream = torch.npu.Stream()
stream.wait_stream(torch.npu.current_stream())
with torch.npu.stream(stream):
    for _ in range(3):
        with ctx(), prefill_graph_scope(full_graph=False):
            graph_body()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with (
        ctx(),
        prefill_graph_scope(full_graph=False),
        torch.npu.graph(g, stream=stream),
    ):
        captured = graph_body()
    for i, live in ((None, 126), (1, 127), (22, 110), (None, 128), (0, 0), (0, 126)):
        ids.zero_()
        if i is not None:
            ids[i] = 1
        bound.fill_(live)
        g.replay()
        with ctx():
            ref = graph_body()
        for a, b in zip(captured[:3], ref[:3]):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
        if live < 128:
            assert captured[1][-1].tolist() == [381, 382, 383, 0, 1, 2]
        if i is not None and i < live:
            assert captured[1][i].tolist() == list(range(383, 377, -1))
        print("REPLAY", i, live, "ok")
    print("GRAPH_REPLAY_PASS")
    from unittest.mock import patch

    for rows in (128, 2048, 8192):
        h = torch.ones(rows, 5120, device=dev, dtype=torch.bfloat16)
        logits = h @ w.T
        ids = torch.zeros(rows, device=dev, dtype=torch.int64)
        bound.fill_(rows)

        def measure(dual):
            torch.npu.synchronize()
            start = time.perf_counter()
            with (
                ctx(),
                prefill_graph_scope(full_graph=False) if dual else nullcontext(),
            ):
                for layer in range(60):
                    o = run()
            torch.npu.synchronize()
            return 1000 * (time.perf_counter() - start), o

        for _ in range(3):
            measure(True)
            measure(False)
        timings = {True: [], False: []}
        for step in range(12):
            for dual in (True, False) if step % 2 else (False, True):
                elapsed, o = measure(dual)
                timings[dual].append(elapsed)
        print(
            "60_layer_cpu_wall_ms",
            rows,
            "dual",
            round(statistics.median(timings[True]), 3),
            "single",
            round(statistics.median(timings[False]), 3),
            "wins",
            sum(a > b for a, b in zip(timings[True], timings[False])),
        )
