"""Isolate JIT specialization by row count and verify row ownership."""

import statistics
import time

import torch
import torch_npu  # noqa: F401
from one_row import row_argmax as single
from row_argmax import row_argmax as original


@torch.inference_mode()
def measure(fn, x, want):
    torch.npu.synchronize()
    start = time.perf_counter()
    out = fn(x)
    torch.npu.synchronize()
    cold = (time.perf_counter() - start) * 1000
    torch.testing.assert_close(out.cpu(), want, atol=0, rtol=0)
    events = [torch.npu.Event(enable_timing=True) for _ in range(51)]
    events[0].record()
    for i in range(1, len(events)):
        fn(x)
        events[i].record()
    torch.npu.synchronize()
    med = statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    return round(cold, 2), round(med * 1000, 2)


torch.set_num_threads(2)
torch.npu.set_device(0)
torch.manual_seed(39)
for rows in (1, 4, 36, 40, 48, 49, 56, 64, 65, 72, 96, 128):
    t = torch.randn(rows, 129280)
    t[0, 7] = t[0, 110000] = 100
    if rows >= 4:
        t[1, 10] = t[1, 42000] = float("nan")
        t[2].fill_(float("-inf"))
        t[3, -1] = float("inf")
    want = t.argmax(dim=-1)
    x = t.npu()
    print(
        "ARG", rows, *measure(original, x, want), *measure(single, x, want), flush=True
    )
print("arg tests passed", flush=True)
