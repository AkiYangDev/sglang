"""Recompute raw latency statistics and check before/after output hashes."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent


def read(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        yield from csv.DictReader(file)


def main():
    samples = defaultdict(list)
    for row in read("timing.csv"):
        samples[row["experiment"], row["arm"]].append(row)
    for (experiment, arm), rows in sorted(samples.items()):
        if not arm.endswith(("pair", "triple", "sample")):
            continue
        times = sorted(float(r["total"]) for r in rows)
        p95 = times[math.ceil(0.95 * len(times)) - 1]
        submit = statistics.median(float(r["enqueue"]) for r in rows)
        print(experiment, arm, len(times), "median / p95 / max / submit (ms)",
              *(round(t, 3) for t in [statistics.median(times), p95, max(times), submit]))

    windows = defaultdict(list)
    for row in read("windows.csv"):
        windows[row["tag"]].append(row)
    for tag, tasks, copies, gates in [("tail39", 984, 104, 96), ("direct39", 824, 8, 32)]:
        rows = windows[tag]
        assert len(rows) == 32
        assert {r["marker"] for r in rows} == {f"{tag}_triple_{i}" for i in range(32)}
        assert all(int(r["tasks"]) == tasks for r in rows)
        assert all(int(r["ConcatD"]) == copies for r in rows)
        assert all(int(r["_silu_mul_kernel"]) == gates for r in rows)
        print(tag, "active (ms)", statistics.median(float(r["active_ms"]) for r in rows))

    outputs = list(read("outputs.csv"))
    assert len(outputs) == 10
    assert all(r["base"] == r["new"] for r in outputs)


if __name__ == "__main__":
    main()
