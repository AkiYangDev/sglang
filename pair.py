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

        sync()
        for i in (0, 1):
            for _ in range(3):
                step(i)
            sync()
        score = check(*outs)
        if n == 16:
            orig = outs[1].clone()
            b = pairs[1][0]
            b.x_A4[:n].zero_()
            step(1)
            sync()
            delta = (orig - outs[1]).abs().max().item()
            assert delta > 0
            q(x, b, 1)
            step(1)
            sync()
            torch.testing.assert_close(orig, outs[1], atol=0, rtol=0)
            say("A4_PERTURB_RESTORE", delta)
        times = {}
        reps = 24 if n <= 256 else 5
        for label, staged in (("moe", False), ("staged", True)):
            for i in (0, 1):
                step(i, staged)
            sync()
            rows = []
            for trial in range(12):
                vals = [0, 0]
                for i in (0, 1) if trial % 2 == 0 else (1, 0):
                    sync()
                    t0 = time.perf_counter_ns()
                    for _ in range(reps):
                        step(i, staged)
                    torch.npu.current_stream().synchronize()
                    vals[i] = (time.perf_counter_ns() - t0) / 1000 / reps
                rows.append(vals)
            times[label] = rows
            med = list(map(statistics.median, zip(*rows)))
            say(
                "MEASURE",
                n,
                label,
                *(round(v, 3) for v in med),
                round(100 * (1 - med[1] / med[0]), 2),
                score,
            )
        with open(f"{os.environ['TAG']}-{rank}.jsonl", "a") as fp:
            fp.write(
                json.dumps(dict(n=n, reps=reps, metrics=score, times=times)) + "\n"
            )
    sync()
    for b, *_ in pairs:
        b.destroy()
    say("DONE")


try:
    with torch.no_grad():
        bench()
finally:
    dist.destroy_process_group()
