import ast
import inspect
import os
import statistics
import timeit
from pathlib import Path

import torch
from sglang.srt.managers import mm_utils
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.multimodal.transport.staged_shm import stage_feature_in_shm

def test_unstaged():
    torch.set_num_threads(2)
    src = Path(__file__).with_name("baseline.py").read_text()
    env = dict(vars(mm_utils))
    exec(src, env)
    baseline = env["_create_posix_segment"]
    current = ShmPointerMMData._create_posix_segment
    assert "_create_posix_segment" in current.__name__
    held = stage_feature_in_shm(torch.ones(64, dtype=torch.uint8))
    print("Plain CPU tensors, one unrelated staged source held")
    print("Paired AB/BA in one process. Median time per dispatch including cleanup.")
    try:
        for size, loops in ((1024, 500), (1536 * 3 * 14 * 14 * 2, 30)):
            x = torch.zeros(size, dtype=torch.uint8)
            def work():
                ShmPointerMMData(x).close_and_unlink()
            samples = [[], []]
            for i in range(32):
                for j in ((0,1) if i%2==0 else (1,0)):
                    ShmPointerMMData._create_posix_segment = [baseline, current][j]
                    ns = timeit.timeit(work, number=loops) * 1e6 / loops
                    if i >= 4:
                        samples[j].append(ns)
            a,b = map(statistics.median, samples)
            diffs = [b-a for a,b in zip(*samples)]
            print(f"{size} bytes: base={a:.3f} us PR={b:.3f} us, PR vs base={100*(b/a-1):+.2f}%")
            print("paired delta Q1/median/Q3 (us)", [round(x,3) for x in statistics.quantiles(diffs,n=4)])
    finally:
        ShmPointerMMData._create_posix_segment = current
    print("No CUDA or NPU execution in this CPU control.")
