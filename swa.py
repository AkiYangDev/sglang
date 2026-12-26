import os
import time
from pathlib import Path
from types import SimpleNamespace as Obj

import torch
import triton
from sglang.kernels.ops.speculative.dspark import commit_swa
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_verify import DsparkVerifyEpilogue

bs = [*range(1, 9), *range(10, 33, 2), *range(40, 65, 4), 72, 80]


def count():
    return len(
        list(
            Path(os.environ["TRITON_CACHE_DIR"]).rglob(
                "*committed_swa_locations*.cubin"
            )
        )
    )


print(
    torch.__version__,
    triton.__version__,
    torch.cuda.get_device_name(),
    commit_swa.__file__,
    flush=True,
)
torch.set_grad_enabled(False)
dev = "cuda"
torch.cuda.set_stream(torch.cuda.Stream())
table = torch.arange(262145, dtype=torch.int64, device=dev) * 3 + 5
pool = Obj(swa_req_ring_size=None, full_to_swa_index_mapping=table)


def lookup(**kw):
    kw.pop("target_hidden", None)
    return TargetHiddenKvInjector.committed_swa_loc(None, pool=pool, **kw)


outputs = []


def run(**kw):
    outputs.append(lookup(**kw))


def data(b):
    loc = torch.arange(b * 6, device=dev, dtype=torch.int64) * 197
    lens = 1 + torch.arange(b, device=dev, dtype=torch.int32) % 6
    return dict(
        cache_loc=loc, cache_loc_2d=loc.view(b, 6), commit_lens=lens, positions=None
    )


def check(res, inputs, gate=1):
    loc = inputs["cache_loc_2d"]
    lens = inputs["commit_lens"]
    assert torch.equal(
        res.view(-1, 6),
        torch.where(
            torch.arange(6, device=dev) < (lens[:, None] * gate), table[loc], -1
        ).int(),
    )


graphs = []
for b in reversed(bs):
    d = data(b)
    x = Obj(
        stride=6,
        _accept=lambda **kw: d["commit_lens"],
        _commit_engram_history=lambda *args: False,
        verify_lens_buf=torch.full((80,), 6, device=dev, dtype=torch.int64),
        inject_gate_buf=torch.zeros(1, dtype=torch.int32, device=dev),
        _post_fold=False,
        folds_static_commit=True,
        _draft_folds_static_commit=False,
        commit_ctx=Obj(kv_injector=Obj(inject_target_hidden=run)),
    )
    fb = Obj(
        batch_size=b,
        input_ids=torch.arange(b * 6, device=dev),
        seq_lens=None,
        req_pool_indices=None,
        out_cache_loc=d["cache_loc"],
        positions=None,
    )
    out = Obj(next_token_logits=None, hidden_states=None)

    def step():
        DsparkVerifyEpilogue._static_epilogue(x, out, fb)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for gate in (0, 1, 0):
        x.inject_gate_buf.fill_(gate)
        graph.replay()
        check(outputs[-1], d, gate)
    graphs.append((graph, x, d, fb, outputs[-1]))
print("captured", len(graphs), "gate flips OK, cubins", count(), flush=True)
for rep in range(3):
    times = {}
    for b in range(80, 63, -1):
        d = data(b)
        graph, x, pad, fb, res = next(
            row for row in reversed(graphs) if row[3].batch_size >= b
        )
        graph.replay()
        check(res, pad, 0)
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        y = lookup(**d)
        torch.cuda.synchronize()
        times[b] = round((time.perf_counter_ns() - t) * 1e-6, 5)
        check(y, d)
    print(
        "eager",
        rep,
        times,
        "sum_ms",
        round(sum(times.values()), 4),
        "cubins",
        count(),
        flush=True,
    )
