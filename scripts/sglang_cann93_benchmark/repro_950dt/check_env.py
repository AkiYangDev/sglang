"""Check the inputs the native Prefill launcher needs before loading a model."""

import os
import re
import sys
from importlib.util import find_spec
from pathlib import Path


def check_import_paths(repo: Path, deps: Path) -> None:
    expected_paths = {
        "sglang": repo / "python",
        "deep_gemm": deps / "deepgemm",
        "sgl_kernel_npu": deps / "qli",
    }
    for name, expected in expected_paths.items():
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"Cannot find {name}; expected it under {expected}")
        # The QLI overlay deliberately symlinks the package's other files
        # to the installed wheel. Check the import entry before resolving links.
        if not Path(spec.origin).absolute().is_relative_to(expected):
            raise ValueError(f"{name} resolved to {spec.origin}; expected it under {expected}")


def check_affinity(devices: str, layout: str, available_cpus: set[int]) -> None:
    device_ids = devices.split(",")
    if (
        len(device_ids) != 8
        or any(re.fullmatch(r"[0-9]+", device) is None for device in device_ids)
        or len(set(map(int, device_ids))) != 8
    ):
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must list eight distinct device IDs")

    ranges = layout.split(";")
    if len(ranges) != len(device_ids):
        raise ValueError("P8_CPU_LAYOUT must list one CPU range per visible device")
    assigned_cpus: set[int] = set()
    for device, cpu_range in zip(device_ids, ranges, strict=True):
        if re.fullmatch(r"[0-9]+-[0-9]+", cpu_range) is None:
            raise ValueError(f"NPU {device}: expected a start-end CPU range, got {cpu_range!r}")
        first_cpu, last_cpu = map(int, cpu_range.split("-"))
        if last_cpu - first_cpu != 11:
            raise ValueError(f"NPU {device}: {cpu_range} must contain exactly 12 CPUs")
        cpus = set(range(first_cpu, last_cpu + 1))
        if not cpus <= available_cpus:
            raise ValueError(f"NPU {device}: CPUs {sorted(cpus - available_cpus)} are unavailable")
        if assigned_cpus & cpus:
            raise ValueError(f"NPU {device}: CPUs {sorted(assigned_cpus & cpus)} are already assigned")
        assigned_cpus.update(cpus)


if __name__ == "__main__":
    repo, deps = map(Path, sys.argv[1:])
    try:
        check_import_paths(repo, deps)
        check_affinity(
            os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            os.environ["P8_CPU_LAYOUT"],
            os.sched_getaffinity(0),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
