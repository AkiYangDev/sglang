import os, sys, time, statistics
from functools import partial
import torch, torch_npu
import torch.distributed as dist
import deep_gemm as dg
from epref48 import make_weights, fill_inputs, reference

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
g = dist.group.WORLD
cpu = dist.new_group(backend="gloo")
g._get_backend(torch.device("npu", rank)).get_hccl_comm_name(rank, init_comm=True)
assert g.size() == 8


def log(*a):
    if not rank:
        print(*a, flush=True)


log("runtime", dg.__file__, dg.get_num_sms())


def buf(n, **kw):
    return dg.SymmBuffer(g, 384, n, 6, 5120, 2304, 1, **kw)


def run(b, n, low=None, scale=1.5):
    y = torch.empty((n, 5120), device="npu", dtype=torch.bfloat16)
    kw = dict(
        shared_l1_weights=shared[0],
        shared_l2_weights=shared[1],
        low_latency=low,
        shared_routed_post_scale=scale,
        activation_clamp=10.0,
    )
    if dg.get_num_sms() == 28:
        kw.update(num_ai_cores=28)
    return partial(dg.fp8_fp4_mega_moe, y, *routed, b, **kw), y


def dry(ops):
    old = dg._C.get_dry_run()
    try:
        dg._C.set_dry_run(True)
        for op in ops:
            op()
    finally:
        dg._C.set_dry_run(old)
    torch.npu.synchronize()
    dist.barrier(group=cpu)


def check(b, n, ll=None):
    data = fill_inputs(b, n)
    op, y = run(b, n, ll)
    op()
    torch.testing.assert_close(
        y.cpu(), reference(*data, 1.5)[:, None].expand_as(y), atol=0, rtol=0
    )


def timepair(a, b, n, reps=3, count=12):
    begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    out = []
    for i in range(count):
        row = [0, 0]
        for j in [1, 0] if i % 2 else [0, 1]:
            op = [a, b][j]
            for _ in range(2):
                op()
            torch.npu.synchronize()
            dist.barrier(group=cpu)
            begin.record()
            for _ in range(reps):
                op()
            end.record()
            end.synchronize()
            row[j] = begin.elapsed_time(end) / reps
        out.append(row)
    log("PAIRS", n, out)
    log(
        "MEDIANS",
        n,
        *[statistics.median(x) for x in zip(*out)],
        100 * statistics.median(y / x - 1 for x, y in out),
    )


def inputs(b, n):
    ids = (
        torch.rand(n, 384, generator=torch.Generator().manual_seed(71 + rank))
        .topk(6)
        .indices
    )
    w = (
        torch.tensor([0.25, 0.25, 0.125, 0.125, 0.125, 0.125])
        .expand_as(ids)
        .contiguous()
    )
    b.x[:n].view(torch.uint8).fill_(56)
    b.x_sf[:n].view(torch.uint8).fill_(127)
    b.topk_idx[:n].copy_(ids)
    b.topk_weights[:n].copy_(w)
    return reference(torch.ones_like(ids, dtype=torch.bool), ids // 48, w, 1.5)


def reject(b):
    try:
        run(b, 1, True)[0]()
    except (RuntimeError, ValueError) as e:
        assert "HT-only" in str(e), str(e)
    else:
        raise AssertionError("LL request accepted")
    try:
        buf(128, base=b, ht_only=False)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched view accepted")


try:
    if sys.argv[1] == "prefill":
        sizes = {
            4096: (950, 710),
            8192: (1620, 1140),
            16384: (2964, 2004),
            32768: (5654, 3734),
        }
        for n, want in sizes.items():
            a = buf(n)
            b = buf(n, ht_only=True)
            actual = (a.num_bytes // 2**20, b.num_bytes // 2**20)
            log("ALLOC", n, *actual)
            assert actual == want
            if n == 4096:
                routed, shared = make_weights(a, rank)
                reject(b)
            v = buf(128, base=b)
            assert v.ht_only and b.buffer.data_ptr() == v.buffer.data_ptr()
            dry([run(a, 0, False)[0], run(b, 0)[0], run(v, 0)[0]])
            log("READY", n)
            check(b, n)
            check(v, 0 if rank % 2 else 128)
            check(b, 1 if rank == 0 else 0)
            check(b, n - rank * 311)
            check(v, 1)
            check(b, 33)
            ea = inputs(a, n)
            eb = inputs(b, n)
            fa, ya = run(a, n, False)
            fb, yb = run(b, n)
            fa()
            fb()
            for y in (ya, yb):
                torch.testing.assert_close(
                    y.cpu(), ea[:, None].expand_as(y), rtol=0, atol=0
                )
            log("EXACT", n)
            timepair(fa, fb, n)
            for y in (ya, yb):
                torch.testing.assert_close(
                    y.cpu(), eb[:, None].expand_as(y), rtol=0, atol=0
                )
            dist.barrier(group=cpu)
            log("PASS", n)
            v.destroy()
            a.destroy()
            b.destroy()
    elif sys.argv[1] == "decode":
        assert dg.get_num_sms() == 28
        a = buf(8192)
        b = buf(8192, ht_only=True)
        c = buf(128)
        log("ALLOC", *[q.num_bytes // 2**20 for q in [a, b, c]])
        routed, shared = make_weights(a, rank)
        reject(b)
        dry([run(a, 0, False)[0], run(b, 0)[0], run(c, 0)[0], run(c, 33)[0]])
        log("READY")
        for i in range(3):
            for n in [8192, 4097, 4096, 33]:
                check(b, n if i != 1 or rank % 2 == 0 else 0)
                check(c, 1 if rank == 0 else 0)
                check(c, 16)
                check(c, 128)
        log("MIXED_PASS")
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            for n in [1, 4, 8, 16, 32, 128, 0]:
                m = n or int(rank == 0)
                tests = []
                for q in (a, c, b):
                    expected = inputs(q, m)
                    f, y = run(q, m, False if q is a else None)
                    for i in range(3):
                        f()
                    torch.npu.synchronize()
                    if m:
                        torch.testing.assert_close(
                            y.cpu(), expected[:, None].expand_as(y), rtol=0, atol=0
                        )
                    dist.barrier(group=cpu)
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        for i in range(8):
                            f()
                    for _ in range(3):
                        graph.replay()
                    torch.npu.synchronize()
                    if m:
                        torch.testing.assert_close(
                            y.cpu(), expected[:, None].expand_as(y), rtol=0, atol=0
                        )
                    tests.append((graph, y))
                log("DECODE_HT_LL", "rows", n, "graph=8")
                timepair(tests[0][0].replay, tests[1][0].replay, n, 8, 16)
                log("DECODE_HT_HTonly", "rows", n, "graph=8")
                timepair(tests[0][0].replay, tests[2][0].replay, n, 8, 12)
                for graph, y in tests:
                    if m:
                        torch.testing.assert_close(
                            y.cpu(), expected[:, None].expand_as(y), rtol=0, atol=0
                        )
                log("PASS", n)
        for q in (a, b, c):
            q.destroy()

    log("DONE")
finally:
    dist.destroy_process_group()
