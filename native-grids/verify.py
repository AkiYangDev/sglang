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

assert len(groups) == 38
for (tp, h, w), (before, after) in groups.items():
    assert len(before) == len(after) == (20 if 2304 <= h * w < (3600 if tp == 2 else 3072) else 6)
    a, b = median(before), median(after)
    print(f"TP{tp} {h}x{w}   {a:.2f} -> {b:.2f} ms   {1 - b / a:.1%} lower")


replay = list(read("block0.csv"))
for row in replay:
    assert row["finite"] == "True"
    if row["stage"].endswith(("_padded", "_repeat", "_gmm_shape")) or row["stage"] in (
        "norm1", "norm2", "rope_q", "rope_gather_k", "gather_v", "fia", "gate"
    ):
        assert int(row["n"]) == 0

for row in read("ablation.csv"):
    assert row["finite"] == "True"
    qkv = row["qfix"] == "True"
    down = row["dfix"] == "True"
    h, w = map(int, row["grid"].split("x"))
    exact = (qkv or h * w > 2336) and (down or h * w > 2544)
    assert (int(row["n"]) == 0) == exact

for row in read("projection-scan.csv"):
    cutoff = {"qkv_full": 2336, "down_full": 2544}.get(row["projection"], 0)
    assert (int(row["mismatches"]) > 0) == (int(row["rows"]) <= cutoff)
print("Precision controls and ablations verified.")
