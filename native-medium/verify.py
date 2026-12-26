"""Check every rank and summarize unprofiled, synchronized rank-0 timings."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


samples = defaultdict(dict)
for row in read("samples.csv"):
    tp, rank, idx = (int(row[k]) for k in ("tp", "rank", "idx"))
    assert row["match"] == "True"
    assert int(row["arm"]) == (0, 1, 1, 0)[idx % 4]
    runs = samples[tp, int(row["h"]), int(row["w"]), idx]
    assert rank not in runs
    runs[rank] = float(row["ms"])

groups = defaultdict(lambda: ([], []))
for (tp, h, w, idx), runs in samples.items():
    assert set(runs) == set(range(tp))
    if idx >= 4:
        groups[tp, h, w][(0, 1, 1, 0)[idx % 4]].append(runs[0])

assert len(groups) == 20
for (tp, h, w), (before, after) in groups.items():
    assert len(before) == len(after) == (20 if 3600 <= h * w < 4900 else 6)
    a, b = median(before), median(after)
    print(f"TP{tp} {h}x{w}   {a:.2f} -> {b:.2f} ms   {1 - b / a:.1%} lower")

precision = list(read("precision.csv"))
assert len(precision) == 60216
assert all(int(r["differences"]) == 0 for r in precision)
for arm in ("0", "1"):
    trace = [r for r in read("profile.csv") if r["arm"] == arm]
    assert len(trace) == 3
    for key in ("projection_ms", "compute_ms", "gather_ms", "range_ms"):
        print(arm, key, round(median(float(r[key]) for r in trace), 3))
