import os
from statistics import median, quantiles
from time import perf_counter_ns

import msgspec
import torch
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.multimodal.transport.staged_shm import stage_feature_in_shm
from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook

WARMUPS = 6
SAMPLES = 60
CHANNELS = 3
PATCH_SIZE = 14


def measure(x, readers, stage):
    start = perf_counter_ns()
    src = stage_feature_in_shm(x) if stage else x
    ready = perf_counter_ns()
    handles = [ShmPointerMMData(src) for _ in range(readers)]
    end = perf_counter_ns()

    assert (src is not x) == stage
    names = ["/dev/shm/" + p.shm_name for p in handles]
    assert len(set(names)) == readers
    links = readers + 1 if stage else 1
    assert all(os.stat(name).st_nlink == links for name in names)
    del src
    for p in handles:
        wire = msgspec.msgpack.encode(p, enc_hook=enc_hook)
        got = msgspec.msgpack.decode(wire, ext_hook=ext_hook).materialize()
        assert torch.equal(x, got)
    assert not any(os.path.exists(name) for name in names)
    return (ready - start) / 1e6, (end - ready) / 1e6, (end - start) / 1e6


def test_handoff():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    for rows in (1536, 8192):
        pixels = torch.randint(256, (rows, CHANNELS, PATCH_SIZE, PATCH_SIZE),
                               dtype=torch.uint8)
        for x in (pixels, pixels.bfloat16()):
            for readers in (1, 4):
                samples = {False: [], True: []}
                for i in range(WARMUPS + SAMPLES):
                    for stage in ((False, True) if i % 2 == 0 else (True, False)):
                        timing = measure(x, readers, stage)
                        if i >= WARMUPS:
                            samples[stage].append(timing)
                for stage, values in samples.items():
                    write, dispatch, total = zip(*values)
                    p95 = quantiles(total, n=100, method="inclusive")[94]
                    print("RESULT", rows, x.dtype, readers, stage, len(total),
                          median(write), median(dispatch), median(total), p95,
                          flush=True)
