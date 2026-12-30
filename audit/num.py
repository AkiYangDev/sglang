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
    for n in (1, 16, 64, 256, 1024, 4096):
        x = torch.randn(n, H, device=device).bfloat16()
        ids = torch.rand(n, E).topk(K, dim=-1).indices.to(device)
        weights = torch.rand(n, K).softmax(-1).to(device)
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

        def rand(*dims):
            return torch.randn(*dims, device=device, dtype=torch.float32)

        residual = rand(n, 4, H).bfloat16()
        args = dict(
            x=x,
            residual=residual,
            shifted_prev_mix=rand(n, 4, 1).sigmoid(),
            post_mix=rand(n, 4, 1).sigmoid() * 2,
            comb_res_mix=rand(n, 4, 4).softmax(-1),
            fn=rand(24, 4 * H) * 0.01,
            mix_scales=rand(3) * 0.1,
            mix_bases=rand(24) * 0.1,
            hc_mult=4,
            hc_norm_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_post_scale=2.0,
            sinkhorn_eps=1e-6,
            num_sinkhorn_iters=20,
            rmsnorm_weight=(1 + rand(H) * 0.1).bfloat16(),
            rmsnorm_eps=1e-6,
            rmsnorm_scale=1.0,
            new_residual=torch.empty_like(residual),
            new_prev_mix=torch.empty(n, 4, 1, device=device),
            new_post_mix=torch.empty(n, 4, 1, device=device),
            new_comb_res_mix=torch.empty(n, 4, 4, device=device),
            y_bf16=torch.empty_like(x),
        )
        slots = [b.mhc_outputs(n, use_a4=bool(i)) for i, (b, _, _) in enumerate(pairs)]

        def direct(i):
            deep_gemm.mega_mhc(**args, **slots[i])
            step(i)

        graphs = []
        sync()
        for i in (0, 1):
            for _ in range(3):
                direct(i)
            sync()
            z = args["y_bf16"].clone()
            b = pairs[i][0]
            reference = outs[i].clone()
            stored = [
                (key, t.view(torch.uint8).clone())
                for key, t in slots[i].items()
                if t is not None
            ]
            q(z, b, i)
            counts = {
                key: (raw != slots[i][key].view(torch.uint8)).sum().item()
                for key, raw in stored
            }
            sync()
            step(i)
            sync()
            err = check(reference, outs[i])
            say("MHC", n, i, counts, err)
            graph = torch.npu.NPUGraph()
            sync()
            with torch.npu.graph(graph):
                direct(i)
            graphs.append(graph)
            for _ in range(4):
                graph.replay()
            sync()
            torch.testing.assert_close(outs[i], reference, atol=0, rtol=0)
        score = check(*outs)
        if n not in (1, 16, 64, 256, 1024, 4096):
            continue

        def stats(a, b):
            a, b = a.double().flatten(), b.double().flatten()
            return [
                float((a - b).norm() / a.norm()),
                float((a @ b) / (a.norm() * b.norm())),
            ]

        def decode(b, mode):
            if mode:
                packed = b.x_A4[:n].cpu().to(torch.uint8)
                idx = (
                    torch.stack([packed % 16, packed // 16], dim=-1)
                    .reshape(n, H)
                    .long()
                )
                values = torch.tensor(
                    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
                )[idx]
                sf = b.x_A4_sf
            else:
                values = b.x[:n].cpu().float()
                sf = b.x_sf
            exp = sf[:n].cpu().view(torch.uint8).reshape(n, -1).int() - 127
            return values * (2.0 ** exp.repeat_interleave(32, dim=-1))

        src = args["y_bf16"].cpu().float()
        a8, a4 = [decode(pairs[i][0], i) for i in (0, 1)]
        result = dict(
            n=n,
            x8=stats(src, a8),
            x4=stats(src, a4),
            delta=stats(a8, a4),
            original=stats(outs[0].cpu(), outs[1].cpu()),
        )

        def compare(z, zero=False):
            ys = []
            for i, (b, _, _) in enumerate(pairs):
                q(z, b, i)
                if zero:
                    b.topk_weights[:n].zero_()
                else:
                    b.topk_weights[:n].copy_(weights)
                sync()
                step(i)
                sync()
                ys.append(outs[i].cpu().float())
            return ys

        s, t = compare(z, True)
        result["shared"] = stats(s, t)
        result["shared_equal"] = torch.equal(s, t)
        u, v = compare(z)
        result["routes"] = stats(u - s, v - t)
        result["full"] = stats(u, v)
        exact = a4.to(device=device, dtype=torch.bfloat16)
        f, g = compare(exact, True)
        a, c = compare(exact)
        d8, d4 = [decode(pairs[i][0], i) for i in (0, 1)]
        result["match_inputs"] = stats(d8, d4)
        result["match_orig4"] = stats(a4, d4)
        result["residual_routes"] = stats(a - f, c - g)
        result["input_only"] = stats(u - s, a - f)
        result["a4_repeat"] = stats(v - t, c - g)
        result["fixed_full"] = stats(a, c)
        result["fixed_shared"] = stats(f, g)
        say(
            "NUM",
            n,
            {k: round(v[0], 6) for k, v in result.items() if isinstance(v, list)},
        )
        with open(f"{os.environ['TAG']}-{rank}.jsonl", "a") as file:
            file.write(json.dumps(result) + "\n")

        del graph, graphs
    sync()
    for b, *_ in pairs:
        b.destroy()
    say("DONE")


try:
    with torch.no_grad():
        bench()
finally:
    dist.destroy_process_group()
