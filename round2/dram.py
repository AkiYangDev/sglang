"""Read socket-local aggregate DDR controller events. Counts only, no task sampling."""

import ctypes
import json
import os
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

libc = ctypes.CDLL(None, use_errno=True)
# This benchmark host is aarch64. The kernel headers define __NR_perf_event_open=241.
PERF_EVENT_OPEN = 241


def attach():
    assert os.uname().machine == "aarch64"
    counters = {}
    for device in sorted(
        Path("/sys/bus/event_source/devices").glob("hisi_sccl*_ddrc*")
    ):
        cpu = int((device / "cpumask").read_text())
        if cpu not in (192, 288):
            continue
        for event in ("flux_rd", "flux_wr"):
            pmu = int((device / "type").read_text())
            config = int((device / "events" / event).read_text().split("=")[-1], 0)
            attrs = struct.pack("IIQQQQQ", pmu, 64, config, 0, 0, 3, 0).ljust(
                64, bytes([0])
            )
            fd = libc.syscall(PERF_EVENT_OPEN, attrs, -1, cpu, -1, 8)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
            counters[fd] = (cpu, event)
    assert len(counters) == 48
    return counters


def sample(fds):
    counts = defaultdict(int)
    for fd, (cpu, event) in fds.items():
        value, elapsed, running = struct.unpack("3Q", os.read(fd, 24))
        assert running == elapsed and running > 0
        counts[str(cpu) + "_" + event] += value
    return dict(time=time.time(), **counts)


if __name__ == "__main__":
    counters = attach()
    try:
        for i in range(int(sys.argv[1])):
            if i and len(sys.argv) > 2 and Path(sys.argv[2]).exists():
                break
            print(json.dumps(sample(counters)), flush=True)
            time.sleep(1)
    finally:
        for fd in counters:
            os.close(fd)
