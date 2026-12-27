"""On an idle host, estimate the read event scale using independent cold CPU array sweeps."""

import ctypes
import json
import os
import sys
from pathlib import Path
from dram import attach, sample

cpu = int(sys.argv[1])
os.sched_setaffinity(0, {cpu})
lib = ctypes.CDLL(None)
lib.memcmp.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
fds = attach()
for mib in (256, 512, 1024):
    n = mib << 20
    a, b = ctypes.create_string_buffer(n), ctypes.create_string_buffer(n)
    assert lib.memcmp(a, b, n) == 0
    start = sample(fds)
    loops = 6
    for i in range(loops):
        assert lib.memcmp(a, b, n) == 0
    end = sample(fds)
    delta = {k: end[k] - start[k] for k in start}
    reads = sum(delta[k] for k in delta if k.endswith("flux_rd"))
    print(
        json.dumps(
            dict(
                cpu=cpu,
                size=2 * loops * n,
                delta=delta,
                bytes_per_rd=2 * loops * n / reads,
            )
        ),
        flush=True,
    )
    del a, b
