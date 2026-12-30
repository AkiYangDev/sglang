from functools import partial
from itertools import pairwise
from pathlib import Path
from statistics import median

import torch
from sglang.srt.layers import engram
from sglang.srt.layers.engram import Engram

source = Path(__file__).with_name("orig.py").read_text()
start = source.index("def engram_gate(")
end = source.index("class Engram(", start)
ref = vars(engram).copy()
# Only load the reference function from the source verified by replay.sh.
exec(source[start:end], ref)  # noqa: S102
engram_gate = ref["engram_gate"]


class Gate:
    gate = Engram.gate
    eps = 1e-6
    clamp_value = 1e-6


def measure(fn):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    baseline = torch.npu.memory_allocated()
    y = fn()
    torch.npu.synchronize()
    peak = (torch.npu.max_memory_allocated() - baseline) / 2**20
    events = [torch.npu.Event(enable_timing=True) for _ in range(21)]
    events[0].record()
    for i in range(1, 21):
        fn()
        events[i].record()
    torch.npu.synchronize()
    return y, peak, median(a.elapsed_time(b) for a, b in pairwise(events))


@torch.inference_mode()
def run():
    torch.npu.set_device(0)
    torch.manual_seed(73)
    g = Gate()
    g.q_weight = torch.randn(4, 5120, device="npu", dtype=torch.bfloat16)
    g.k_weight = torch.randn_like(g.q_weight)
    for n in (64, 511, 512, 513, 1024, 1025, 1536, 2048):
        x = torch.randn(n, 4, 5120, device="npu", dtype=torch.bfloat16)
        kv = torch.randn(n, 5 * 5120, device="npu", dtype=torch.bfloat16)
        ids = torch.arange(n, device="npu", dtype=torch.long) % 13
        for image in (None, 0):
            g.image_token_id = image
            base = partial(
                engram_gate,
                x,
                kv,
                g.q_weight,
                g.k_weight,
                g.eps,
                g.clamp_value,
                ids if image is not None else None,
                image,
            )
            new = partial(g.gate, x, kv, input_ids=ids)
            for fn in (base, new):
                fn()
            a, p1, t1 = measure(base)
            b, p2, t2 = measure(new)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            if image is not None:
                torch.testing.assert_close(b[::13], x[::13], atol=0, rtol=0)
            print("GATE", n, image, p1, p2, round(t1, 4), round(t2, 4), flush=True)
            del a, b
    print("gate tests passed", flush=True)


run()
