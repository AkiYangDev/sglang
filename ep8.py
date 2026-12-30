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
        config=NS(model_type="deepseek_v41",num_hash_layers=3),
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
    assert p.low_latency is False
    p.pack_routed_weights(layer)
    dev = torch.device("npu", r)
    b4 = mm._prepare_deepgemm_workspace(p, dev, False)
    views=p.route_slots(False,4096)
    assert views[0].data_ptr()==b4.topk_idx.data_ptr() and views[1].data_ptr()==b4.topk_weights.data_ptr()
    assert p.route_slots(False,4097) is None and p.route_slots(True,4096) is None
    calls=[]
    run=p._run_tile
    def traced(buf,x,ids,weights,out):
        calls.append(x.size(0))
        print("enter",r,len(calls),x.size(0),time.time(),flush=True)
        run(buf,x,ids,weights,out)
    p._run_tile=traced
    if r==0:print("slots and capacity verified",torch.npu.get_device_properties(0).cube_core_num,flush=True)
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

    skew=[4097,4096,1025,1,0,33,257,2048]
    for rows in [skew,skew,[4096]*8,[4097]*8,[8192]*8,[1]*8,skew]:
        calls.clear()
        result=step(p,b4,rows[r],max(rows))
        torch.testing.assert_close(result.cpu(),expected[:rows[r]],atol=0,rtol=0)
        assert calls==[min(4096,max(0,rows[r]-start)) for start in range(0,max(rows),4096)]
        dist.barrier(group=cpu)
        if r==0:print("exact",rows,flush=True)
    torch.npu.synchronize()
    b4.destroy()
    if r==0:print("EP8_PASS",flush=True)
finally:
    dist.destroy_process_group()
