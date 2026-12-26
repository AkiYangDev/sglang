"""Check the 72 MindStudio windows and recompute paired percentiles."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def read(filename):
    with (ROOT / filename).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


def report(name, values):
    values = sorted(values)
    p95 = values[math.ceil(0.95 * len(values)) - 1]
    print(name, len(values), *(round(t, 3) for t in (median(values), p95, max(values))))


def main():
    windows = list(read("timeline.csv"))
    assert len(windows) == 72
    for idx, row in enumerate(windows):
        assert row["marker"] == f"sched40_triple_{idx}"
        assert int(row["tasks"]) == 824
        span = float(row["active_ms"]) + float(row["gaps_ms"])
        assert math.isclose(span, float(row["compute_span_ms"]))
    cases = defaultdict(list)
    samples = defaultdict(list)
    for row in read("placement.csv"):
        arm = row["arm"]
        cases[arm].append(row["case"])
        samples[(arm.removesuffix("rep"), row["case"])].append(float(row["total_ms"]))
    assert len(cases) == 4
    assert all(seq == cases["free40"] and len(seq) == 408 for seq in cases.values())
    for name, data in sorted(samples.items()):
        report(name, data)
    switches = defaultdict(list)
    for row in read("crossover.csv"):
        switches[row["placement"]].append(float(row["elapsed_ms"]))
    for name, data in sorted(switches.items()):
        report(name, data)


if __name__ == "__main__":
    main()
