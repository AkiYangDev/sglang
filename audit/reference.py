import json, os, time, statistics
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist
from deep_gemm.mega import inference as dg
import deep_gemm

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
group = dist.group.WORLD
cpu = dist.new_group(backend="gloo")
device = torch.device("npu", rank)
group._get_backend(device).get_hccl_comm_name(rank, init_comm=True)
world = group.size()
H, M, K, cap = 5120, 2304, 6, 4096
E = 48 * world


def say(*args):
    if rank == 0:
        print(*args, flush=True)


def sync():
    torch.npu.synchronize()
    if world > 1:
        dist.barrier(group=cpu)


def raw(a, b, shared):
    shape = (a, b) if shared else (48, a, b // 2)
    # Dense, finite FP4 weights. Each byte stores two E2M1 values.
    if shared:
        w = (torch.randn(*shape, device=device) * 1.5).to(torch.float8_e4m3fn)
    else:
        w = torch.randint(-128, 128, shape, dtype=torch.int8, device=device)
    sf = torch.full((*shape[:-1], b // 32), 120, dtype=torch.uint8, device=device)
    return w, sf.view(torch.int16)


def q(x, b, mode):
    t, s = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=1,
        round_mode="rint",
        dst_type=torch.float8_e4m3fn,
        block_size=32,
        scale_alg=1,
        max_low_bound=1e-4,
    )
    n = x.shape[0]
    b.x[:n].copy_(t)
    b.x_sf[:n].copy_(s.contiguous().view(torch.int16).reshape(n, -1))
    if mode:
        t, s = torch_npu.npu_dynamic_mx_quant(
            x,
            axis=1,
            round_mode="rint",
            dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32,
            scale_alg=2,
            dst_type_max=7.25,
        )
        b.x_A4[:n].copy_(t.contiguous().view(torch.int8).reshape(n, -1))
        b.x_A4_sf[:n].copy_(s.contiguous().view(torch.int16).reshape(n, -1))


def check(a, b):
    a = a.cpu().float().flatten()
    b = b.cpu().float().flatten()
    assert (
        torch.isfinite(a).all()
        and torch.isfinite(b).all()
        and a.norm() > 0
        and b.norm() > 0
    )
    return dict(
        cos=torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        rel_l2=((a - b).norm() / a.norm()).item(),
    )


def bench():
    torch.manual_seed(1509 + rank)
    say(
        "ENV",
        torch.__version__,
        torch_npu.__version__,
        deep_gemm.get_num_sms(),
        world,
        E,
    )
    routed = (raw(M * 2, H, False), raw(H, M, False))
    shared = (raw(M * 2, H, True), raw(H, M, True))
    gate_up, down = [w[0].cpu() for w, _ in routed]
    for w, s in shared:
        w.view(torch.uint8).zero_()
    pairs = []
    for mode in (False, True):
        b = dg.SymmBuffer(
            group,
            hidden=H,
            intermediate_hidden=M,
            num_experts=E,
            num_topk=K,
            num_shared_experts=1,
            num_max_tokens_per_rank=cap,
            input_dtype=torch.int8 if mode else torch.float8_e4m3fn,
        )
        pairs.append((b, b.transform_weights(*routed), b.transform_weights(*shared)))
        say("BUFFER", mode, b.num_bytes, b.mma_type)
    del routed, shared
    sync()
    for n in (64,):
        x = torch.randn(n, H, device=device).bfloat16()
        ids = torch.rand(n, E).topk(K, dim=-1).indices.to(device)
        weights = torch.rand(n, K).softmax(-1).to(device)
        ids = torch.arange(K).repeat(n, 1).to(device) + 48 * rank
        weights.zero_()
        weights[:, 0].fill_(1)
        outs = [torch.empty_like(x), torch.empty_like(x)]
        for mode, (b, _, _) in enumerate(pairs):
            q(x, b, mode)
            b.topk_idx[:n].copy_(ids)
            b.topk_weights[:n].copy_(weights)

        def step(i, staged=False):
            b, wr, ws = pairs[i]
            if staged:
                q(x, b, i)
            dg.fp8_fp4_mega_moe(
                outs[i],
                *wr,
                b,
                shared_l1_weights=ws[0],
                shared_l2_weights=ws[1],
                low_latency=False,
                activation_clamp=10.0,
                y_fp4=b.x_A4[:n] if i else None,
            )

        for i in (0, 1):
            sync()
            step(i)
        sync()

        levels = torch.tensor([0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

        def unpack(w):
            w = w.to(torch.uint8)
            codes = torch.stack([w % 16, w // 16], dim=-1).flatten(-2).long()
            return levels[codes % 8] * torch.where(codes < 8, 1.0, -1.0)

        def inputs(i):
            b = pairs[i][0]
            if i:
                t = unpack(b.x_A4[:n].cpu())
                sf = b.x_A4_sf
            else:
                t = b.x[:n].cpu().float()
                sf = b.x_sf
            scale = 2.0 ** (sf[:n].cpu().view(torch.uint8).reshape(n, -1).int() - 127)
            return t * scale.repeat_interleave(32, -1)

        def quant(a, i):
            if i == 2:
                return a
            t = a.reshape(n, -1, 32)
            peak = t.abs().amax(-1, keepdim=True)
            sf = 2.0 ** torch.ceil(
                torch.log2(peak.clamp_min(1e-4) / (7.25 if i else 448))
            )
            v = t / sf
            if i:
                dist = (v.abs()[..., None] - levels).abs()
                order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
                out = levels[order[dist[..., order].argmin(-1)]] * v.sign()
            else:
                out = v.clamp(-448, 448).to(torch.float8_e4m3fn).float()
            return (out * sf).view_as(a)

        def err(a, b):
            return float((a - b).double().norm() / a.double().norm())

        xs = [inputs(i) for i in (0, 1)]
        ys = [y.cpu().float() for y in outs]
        gate_up = unpack(gate_up) / 128
        down = unpack(down) / 128
        data = {}

        def reference(z, j):
            gate, up = (z @ gate_up.T).bfloat16().float().chunk(2, 1)
            h = torch.nn.functional.silu(gate.clamp_max(10)) * up.clamp(-10, 10)
            return (quant(h, j) @ down.T).bfloat16().float()

        gold = reference(x.cpu().float(), 2)
        refs = [[reference(z, j) for j in (0, 1)] for z in xs]
        for i in (0, 1):
            data["input" + str(i)] = err(xs[i], quant(x.cpu().float(), i))
            data["ref" + str(i)] = err(refs[i][i], ys[i])
            data["cross" + str(i)] = err(refs[i][1 - i], ys[i])
            data["vs_bf16_" + str(i)] = err(gold, ys[i])
        data["only_input"] = err(refs[0][0], refs[1][0])
        data["only_intermediate"] = err(refs[0][0], refs[0][1])
        data["both"] = err(refs[0][0], refs[1][1])
        data["actual"] = err(ys[0], ys[1])
        print("REFERENCE", rank, json.dumps(data), flush=True)
        Path(f"{os.environ['TAG']}-{rank}.json").write_text(json.dumps(data))
    sync()
    for b, *_ in pairs:
        b.destroy()
    say("DONE")


try:
    with torch.no_grad():
        bench()
finally:
    dist.destroy_process_group()
