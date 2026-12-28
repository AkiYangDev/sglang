"""Summarize individual turns and complete groups in cache-timings.csv (Python 3.8+)."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

columns = ("processor_ms", "assembly_through_sync_ms", "total_ms")
samples = defaultdict(lambda: defaultdict(list))
with Path(__file__).with_name("cache-timings.csv").open(newline="") as f:
    for row in csv.DictReader(f):
        key = row["policy"], row["png_wh"], row["revision"]
        group = samples[key][int(row["group"])]
        assert int(row["turn"]) == len(group) + 1
        group.append(tuple(float(row[c]) for c in columns))

for (policy, size, revision), groups in samples.items():
    print(policy, size, revision, len(groups), "groups")
    turns = 3 if policy == "reuse" else 1
    assert all(len(g) == turns for g in groups.values())
    print("  turn   processor   assembly+sync   total (P50, ms)")
    for i in range(turns):
        stages = zip(*(g[i] for g in groups.values()))
        print(f"{i + 1:6}", *(f"{median(stage):11.2f}" for stage in stages))
    totals = [sum(row[-1] for row in g) for g in groups.values()]
    p95 = quantiles(totals, n=20, method="inclusive")[18]
    print(f"  group total (ms) P50 {median(totals):.3f}  P95 {p95:.3f}")
