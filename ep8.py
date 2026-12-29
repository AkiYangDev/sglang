# Run with torchrun on one 8-device host, see README.md.
import os
from types import SimpleNamespace as NS

import deep_gemm
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - register the NPU backend

print("wheel:", deep_gemm.__file__, deep_gemm.__version__, flush=True)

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
# Only the scheduler metadata and the model configuration are stand-ins.
# The device group uses HCCL and the tile barrier uses Gloo.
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
dg.get_schedule = lambda: NS(chunked_prefill_size=8192)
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


# One nonzero in each row makes the full output predictable on the CPU.
# The bit patterns for 1 are 56 in E4M3 and 2 in the low E2M1 nibble.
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
    provider = dg.DeepGemmMegaMoE(cfg, 8192, 512)
    provider.configure_layer(m)
    provider.pack_routed_weights(layer)
    provider.prepare_workspace(torch.device("npu", r), is_draft=False)
    for rows in ([257] * 8, [4097, 4096, 1025, 1, 0, 33, 257, 2048]):
        n = rows[r]
        slots = torch.arange(K)
        masks = torch.arange(n)[:, None]
        active = masks.bitwise_and(1 << slots) != 0
        owners = (masks + slots) % 8
        ids = (owners * (E // 8)).masked_fill(~active, -1)
        route = (1 + slots.float()) / 17
        state = NS(
            deepgemm=provider,
            buffer_capacity=provider.capacity,
            max_rows=max(rows),
            topk_ids=ids.npu(),
            topk_weights=route.expand_as(ids).contiguous().npu(),
        )
        x = torch.ones((n, H), dtype=torch.bfloat16, device="npu")
        if max(rows) == 257:
            x[:, 1:] = torch.randint(
                -1, 2, (n, H - 1), device="npu", dtype=torch.int32
            ).bfloat16()
            state.topk_weights, state.topk_ids = bf16_mega_gate(
                x, w, K, routed_scaling_factor=1.0, ep_rank=r
            )
            logits = x.cpu().float() @ w.cpu().float().T
            scores = torch.nn.functional.softplus(logits).sqrt()
            chosen = state.topk_ids.cpu()
            sel = scores.gather(1, chosen)
            selected = sel / sel.sum(-1, keepdim=True)
            err = (
                (scores.topk(K).values - sel.sort(descending=True).values)
                .abs()
                .max()
                .item()
            )
            we = (state.topk_weights.cpu() - selected).abs().max().item()
            assert err < 1e-5 and we < 1e-5
            print("linked gate", r, err, we, flush=True)
            owners = chosen // (E // 8)
            ref = reference(
                torch.ones_like(owners, dtype=torch.bool), owners, selected, 1.5
            )[:, None].expand(n, H)
        else:
            ref = reference(active, owners, route, 1.5)[:, None].expand(n, H)
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops as disp

        # The scheduler advertises one padded slot even on the idle rank.
        # Use the real dispatcher to derive the common number of tiles.
        published = [max(1, k) for k in rows]
        disp.is_dp_attention_enabled = lambda: True
        disp.get_dp_global_num_tokens = lambda: published
        disp.get_forward = lambda: NS(npu_moe_valid_topk_ids=False)
        d = NS(
            deepgemm=provider,
            ep_rank=r,
            ep_size=8,
            _fused_buffer_capacity=8192,
            ep_group=dist.group.WORLD,
        )
        state = disp.AscendOpsDispatcher._dispatch_fused_op(
            d, x, state.topk_weights, state.topk_ids, max(rows) > 512
        ).forward_state
        if not r:
            print("DP bounds", published, flush=True)
        y = run_mega_moe(x, cfg, state)
        torch.testing.assert_close(y.cpu(), ref, rtol=0, atol=0)
        dist.barrier(group=cpu)
        if not r:
            print("BF16 exact PASS", rows, flush=True)
finally:
    for _, buf in buffers.values():
        buf.destroy()
    dist.destroy_process_group()
