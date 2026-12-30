import os
from types import SimpleNamespace as NS

import deep_gemm
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - register the NPU backend

print("wheel:", deep_gemm.__version__, flush=True)

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate
from sglang.srt.hardware_backend.npu.moe import deepgemm as dg
from sglang.srt.hardware_backend.npu.moe.mega_moe import run_mega_moe


def reference(active, owners, route_weights, scale):
    # Both first projections produce 1. Each expert down projection scales by 2**(-rank).
    gate = torch.nn.functional.silu(torch.tensor(1.0))
    down = torch.exp2(-owners.float()).masked_fill(~active, 0)
    shared = gate.to(torch.float8_e4m3fn).float()
    if scale is None:
        weighted = (gate * route_weights).to(torch.float8_e4m3fn).float()
        routed = (down * weighted).sum(dim=1)
    else:
        # Round the routed sum once before scaling, even for scale=1.
        routed = (down * shared * route_weights).sum(dim=1).bfloat16().float() * scale
    return (shared + routed).bfloat16()


r = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(r)
dist.init_process_group("hccl")
assert dist.get_world_size() == 8
cpu = dist.new_group(backend="gloo")
g = NS(
    device_group=dist.group.WORLD,
    cpu_group=cpu,
    world_size=8,
    rank_in_group=r,
    ranks=list(range(8)),
)
dg.get_parallel = lambda: NS(
    tp_group=g, moe_ep_group=g, attn_dp_size=8, attn_dp_rank=r, attn_cp_size=1
)

from sglang.srt.model_executor.cuda_graph_config import Backend
import sglang.srt.runtime_context as rt
from sglang.srt.hardware_backend.npu.moe import mega_moe as mm

rt.get_model = lambda: NS(weight_cache_mode="off")
dg.get_exec = lambda: NS(
    graph=NS(cuda_graph_config=NS(prefill=NS(backend=Backend.DISABLED))),
    deterministic=NS(enable_deterministic_inference=False),
    features=NS(enable_memory_saver=False),
    moe=NS(enable_eplb=False, ep_dispatch_algorithm=None),
)
dg.is_sbo_enabled = dg.is_tbo_enabled = lambda: False
buffers = {}
mm.get_buffer = lambda *a: buffers
H, M, E, K = 5120, 2304, 384, 6


def proj(n, k, shared=False, exp=0):
    sz = () if shared else (E // 8,)
    w = torch.zeros((*sz, n, k if shared else k // 2), dtype=torch.uint8, device="npu")
    w[..., 0] = 56 if shared else 2
    sf = torch.full((*sz, n, k // 32), 127 + exp, dtype=torch.uint8, device="npu")
    if shared:
        return NS(
            weight=w.view(torch.float8_e4m3fn).T,
            weight_scale_inv=sf.view(n, k // 64, 2).transpose(0, 1),
            bias=None,
        )
    return w, sf


try:
    torch.manual_seed(1234 + r)
    x = torch.randn(32, H, device="npu", dtype=torch.bfloat16)
    w = torch.randn(E, H, device="npu", dtype=torch.bfloat16) * (H**-0.5)
    weights, ids = bf16_mega_gate(x, w, K, routed_scaling_factor=1.5, ep_rank=r)
    scores = torch.nn.functional.softplus(x.cpu().float() @ w.cpu().float().T).sqrt()
    sel = scores.gather(1, ids.cpu())
    err = (scores.topk(K).values - sel.sort(descending=True).values).abs().max().item()
    we = (weights.cpu() - 1.5 * sel / sel.sum(-1, keepdim=True)).abs().max().item()
    print(r, "gate max score and weight errors", err, we, flush=True)
    assert err < 0.005 and we < 0.002
    a, b = proj(2 * M, H)
    c, d = proj(H, M, exp=-r)
    layer = NS(
        w13_weight=a,
        w13_weight_scale_inv=b,
        w2_weight=c,
        w2_weight_scale_inv=d,
        is_draft=False,
    )
    cfg = NS(
        layer=layer,
        hidden_size=H,
        intermediate_size_per_partition=M,
        num_experts=E,
        top_k=K,
        activation="silu",
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        swiglu_limit=10.0,
    )
    m = NS(
        config=NS(model_type="deepseek_v41"),
        n_shared_experts=1,
        _shared_expert_tp1=True,
        is_hash=False,
        routed_scaling_factor=1.5,
        routed_scaling_factor_fused_in_topk=False,
        shared_experts=NS(
            gate_up_proj=proj(2 * M, H, True), down_proj=proj(H, M, True)
        ),
    )
    import copy, time, statistics

    rt.get_schedule = lambda: NS(chunked_prefill_size=8192)
    rt.get_exec = dg.get_exec
    dg.get_buffer = mm.get_buffer
    mm.get_spec = lambda: NS(speculative_algorithm="DSPARK")
    cap = mm.deepgemm_workspace_capacity(8192, 128)
    assert cap == 4096
    p = dg.DeepGemmMegaMoE(cfg, cap)
    p.configure_layer(m)
    p.low_latency = False  # compare one vs two calls with general Combine throughout
    p.pack_routed_weights(layer)
    dev = torch.device("npu", r)
    b4 = mm._prepare_deepgemm_workspace(p, dev, False)
    ds = dict(p.geometry, num_experts=128, num_topk=3)
    draft_view = mm._get_mega_moe_buffer(dev, p.group, ds, provider=p, is_draft=True)
    assert draft_view.buffer.data_ptr() == b4.buffer.data_ptr()
    draft_own = p.ops.SymmBuffer(p.group, **ds)
    assert draft_own.buffer.data_ptr() != b4.buffer.data_ptr()
    q = copy.copy(p)
    q.capacity = 8192
    q.geometry = dict(p.geometry, num_max_tokens_per_rank=8192)
    b8 = q.ops.SymmBuffer(p.group, **q.geometry)
    sizes = [b4.buffer.nbytes, b8.buffer.nbytes, draft_own.buffer.nbytes]
    sizes8 = [None] * 8
    dist.all_gather_object(sizes8, sizes, group=cpu)
    assert all(v == sizes for v in sizes8)
    if r == 0:
        print("bytes_8_ranks_agree", sizes, "draft_alias_verified", flush=True)
    x = torch.ones(8192, H, dtype=torch.bfloat16, device=dev)
    torch.manual_seed(8834 + r)
    ids = torch.rand(8192, E).topk(K).indices
    route = (
        torch.tensor([0.25, 0.25, 0.125, 0.125, 0.125, 0.125])
        .expand_as(ids)
        .contiguous()
    )
    expected = reference(
        torch.ones_like(ids, dtype=torch.bool), ids // (E // 8), route, 1.5
    )[:, None].expand(-1, H)
    idx, weights = ids.npu(), route.npu()

    def step(obj, buf, n, peak):
        state = NS(
            topk_ids=idx[:n], topk_weights=weights[:n], buffer_capacity=obj.capacity
        )
        return obj.run(x[:n], buf, state, peak)

    pairs = [(p, b4), (q, b8)]
    for rows in [
        [4096] * 8,
        [4097] * 8,
        [8192] * 8,
        [4097, 4096, 1025, 1, 0, 33, 257, 2048],
    ]:
        for obj, buf in pairs:
            result = step(obj, buf, rows[r], max(rows))
            torch.testing.assert_close(
                result.cpu(), expected[: rows[r]], atol=0, rtol=0
            )
            dist.barrier(group=cpu)
        if r == 0:
            print("exact", rows, flush=True)
    for n in (4096, 4097, 8192):
        for rep in range(8):
            for obj, buf in pairs[:: 1 if rep % 2 == 0 else -1]:
                torch.npu.synchronize()
                dist.barrier(group=cpu)
                start = time.perf_counter()
                for _ in range(6):
                    step(obj, buf, n, n)
                torch.npu.synchronize()
                elapsed = torch.tensor(
                    [(time.perf_counter() - start) * 1000 / 6], dtype=torch.float64
                )
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=cpu)
                if r == 0:
                    print(
                        "time_ms",
                        n,
                        rep,
                        obj.capacity,
                        round(elapsed.item(), 6),
                        flush=True,
                    )
    dist.barrier(group=cpu)
    torch.npu.synchronize()
    for buf in (b8, draft_own, draft_view, b4):
        buf.destroy()
    if r == 0:
        print("DONE", flush=True)
finally:
    dist.destroy_process_group()
