import os
from types import SimpleNamespace as NS

import sgl_kernel_npu
import deep_gemm
import torch
import torch.distributed as dist
import torch_npu

print("wheel:", deep_gemm.__file__, deep_gemm.__version__, flush=True)

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate
from sglang.srt.hardware_backend.npu.moe import deepgemm as dg
from sglang.srt.hardware_backend.npu.moe.mega_moe import run_mega_moe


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
rt.get_schedule = lambda: NS(chunked_prefill_size=8192)
dg.get_exec = rt.get_exec = lambda: NS(
    graph=NS(cuda_graph_config=NS(prefill=NS(backend=Backend.DISABLED))),
    deterministic=NS(enable_deterministic_inference=False),
    features=NS(enable_memory_saver=False),
    moe=NS(enable_eplb=False, ep_dispatch_algorithm=None),
)
dg.is_sbo_enabled = dg.is_tbo_enabled = lambda: False
buffers = {}
dg.get_buffer = mm.get_buffer = lambda *a: buffers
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
    a, b = proj(2 * M, H)
    c, d = proj(H, M, exp=-r)
    layer = NS(
        w13_weight=a,
        w13_weight_scale_inv=b,
        w2_weight=c,
        w2_weight_scale_inv=d,
        is_draft=False,
        _mega_moe_w4a4=True,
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
        config=NS(model_type="deepseek_v41", num_hash_layers=1),
        n_shared_experts=1,
        _shared_expert_tp1=True,
        is_hash=False,
        routed_scaling_factor=1.5,
        routed_scaling_factor_fused_in_topk=dg.should_scale_in_topk(K, w4a4=True),
        shared_experts=NS(
            gate_up_proj=proj(2 * M, H, True), down_proj=proj(H, M, True)
        ),
    )
    provider = dg.DeepGemmMegaMoE(cfg, mm.deepgemm_workspace_capacity(8192, 512))
    provider.configure_layer(m)
    provider.pack_routed_weights(layer)

    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.layers.moe.mega_moe import mega_moe_input_in_buffer
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import bind_moe_input
    import time

    print(
        "RANK",
        r,
        "cores",
        deep_gemm.get_num_sms(),
        "capacity",
        provider.capacity,
        "source",
        dg.__file__,
        flush=True,
    )
    assert provider.capacity == 4096 and str(dg.__file__).startswith("/work/")
    assert mhc._model_ops is not None and mhc._is_npu
    buf = mm._prepare_deepgemm_workspace(
        provider, torch.device("npu", r), is_draft=False
    )
    assert buf.mma_type == "fp4xfp4"
    bf = torch.bfloat16

    def rand(*sizes):
        return torch.randn(*sizes, dtype=torch.float32, device="npu")

    hc_cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, H, True, False)
    norm = NS(
        weight=(1 + rand(H) * 0.1).to(bf),
        variance_epsilon=1e-6,
        variance_size_override=None,
        cast_x_before_out_mul=False,
    )
    hc = mhc.HcSubLayer(
        hc_cfg, rand(24, 4 * H) * 0.01, rand(3) * 0.1, rand(24) * 0.1, norm
    )
    target = NS(
        hc_cfg=hc_cfg,
        mlp=NS(experts=NS(is_draft=False, dispatcher=NS(fused_experts=provider))),
    )
    bound = bind_moe_input(target)
    assert bound is not None
    boundary = mhc.make_boundary(norm, accepts_mxfp8=False, hc=hc, mega_moe_input=bound)

    def fence():
        torch.npu.synchronize()
        dist.barrier(group=cpu)

    def run(rows, seed):
        n = rows[r]
        torch.manual_seed(seed + r)
        x = rand(n, H).to(bf)
        residual = rand(n, 4, H).to(bf)
        coeff = (
            rand(n, 4).sigmoid(),
            rand(n, 4).sigmoid() * 2,
            rand(n, 4, 4).softmax(-1),
        )

        def once(stage):
            if n:
                # BF16-only MegaMHC and a separate quantization are the control.
                nxt = (
                    boundary._replace(mega_moe_input=lambda _: None)
                    if stage
                    else boundary
                )
                state = mhc._post_fusion(hc, x, residual, coeff, nxt)
                z = mhc.combine(hc, state)
                assert mega_moe_input_in_buffer(z, buf, n) == (n <= 4096 and not stage)
                slots = None if stage or n > 4096 else provider.route_slots(False, n)
                wgt, idx = bf16_mega_gate(
                    z, w, K, routed_scaling_factor=1.0, ep_rank=r, out=slots
                )
            else:
                z = x
                idx = torch.empty(0, K, device="npu", dtype=torch.int64)
                wgt = torch.empty(0, K, device="npu", dtype=torch.float32)
            saved = (z, idx.clone(), wgt.clone())
            call = NS(
                deepgemm=provider,
                buffer_capacity=provider.capacity,
                max_rows=max(rows),
                topk_ids=idx,
                topk_weights=wgt,
            )
            fence()
            y = run_mega_moe(z, cfg, call)
            fence()
            return (*saved, y)

        ref = once(True)
        test = once(False)
        for key, aa, bb in zip(("norm", "ids", "weights", "experts"), ref, test):
            assert torch.isfinite(bb).all().item(), (r, key, "nonfinite")
            torch.testing.assert_close(
                aa.cpu(),
                bb.cpu(),
                atol=0,
                rtol=0,
                msg=lambda msg: f"rank={r} {key} {msg}",
            )
        if n:
            assert test[-1].abs().max().item() > 0 and test[1].amin().item() >= 0
        fence()
        if not r:
            print(
                "EP8 PASS",
                rows,
                "same norm, TopK IDs, weights and expert outputs",
                flush=True,
            )
        return test

    run([257] * 8, 9000)
    prev = None
    for maximum in (4096, 4097, 8192):
        rows = [maximum, 4096, 1025, 1, 0, 33, 257, 2048]
        cur = run(rows, 9010)
        if r and prev is not None:
            for a, b in zip(prev, cur):
                torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
        prev = cur
        fence()
        if not r:
            print("PEER PASS", maximum, flush=True)
    run([17, 0, 4097, 8192, 4096, 4095, 1, 256], 9020)
    if not r:
        print("EP8 COMPLETE", flush=True)
finally:
    for _, buf in buffers.values():
        buf.destroy()
    dist.destroy_process_group()
