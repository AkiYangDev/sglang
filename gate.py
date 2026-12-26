import json
import statistics
from unittest.mock import patch

import torch
import triton
from sglang.srt.layers import engram as base
from sglang.srt.layers import test_pr_gate as pr

torch.manual_seed(41)
print(
    torch.cuda.get_device_name(),
    torch.__version__,
    triton.__version__,
    base.__file__,
    pr.__file__,
)
assert base.fused_engram_gate is not pr.fused_engram_gate


def timeit(g):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(50):
        g.replay()
    b.record()
    b.synchronize()
    return 1000 * a.elapsed_time(b) / 50


def case(n, d, mode, dtype=torch.bfloat16):
    def rand(shape, dt=dtype):
        return torch.randn(shape, device="cuda", dtype=dt)

    x, kv = rand((n, 4, d)), rand((n, 5 * d))
    wt = torch.float32 if mode == 1 else dtype
    q, k = rand((4, d), wt), rand((4, d), wt)
    ids = (
        torch.arange(n, dtype=torch.int32 if mode == 1 else torch.int64, device="cuda")
        % 5
        if mode
        else None
    )
    args = (x, kv, q, k, 1e-6, 1e-6, ids, 0 if mode else None)
    graphs = []
    outs = []
    for mod in (base, pr):
        with patch.object(
            mod, "fused_engram_gate", wraps=mod.fused_engram_gate
        ) as kernel:
            eager = mod.engram_gate(*args)
            kernel.assert_called_once()
        if mod is base:
            ref = eager
        else:
            assert torch.equal(ref.view(torch.int16), eager.view(torch.int16))
        for _ in range(4):
            mod.engram_gate(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = mod.engram_gate(*args)
        graphs.append(graph)
        outs.append(out)
    for j in range(3):
        x.normal_()
        kv.normal_()
        if mode:
            ids.add_(1).remainder_(5)
        for g in graphs:
            g.replay()
        assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
        assert torch.equal(outs[0], base.engram_gate(*args))
        assert torch.isfinite(outs[1]).all()
        if mode:
            assert torch.equal(outs[1][ids == 0], x[ids == 0])
    samples = [[], []]
    for _ in range(30):
        for g in graphs:
            g.replay()
    for rep in range(12):
        for i in (rep % 2, 1 - rep % 2):
            samples[i].append(timeit(graphs[i]))
    print(
        json.dumps(
            dict(
                n=n,
                d=d,
                mode=mode,
                dtype=str(dtype),
                us=list(map(statistics.median, samples)),
                samples=samples,
            )
        )
    )


with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
    for d in (4096, 5120):
        for n in (1, 255, 256, 320, 480):
            for mode in (0, 1, 2):
                case(n, d, mode)
        for mode in (0, 1, 2):
            case(256, d, mode, torch.float32)
print("PASS")
