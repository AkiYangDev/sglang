"""Run with Python 3 in the directory containing the CSVs."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


norm = list(read("norm.csv"))
assert len(norm) == 260
for field in ("rows", "elements", "mean", "rstd", "bf16", "tree_inv", "op"):
    print(field, sum(int(row[field]) for row in norm))
for row in norm:
    for key in (
        "ref",
        "square",
        "sqrt",
        "tree_inv",
        "tree_output",
        "weight",
        "weight_bf16",
        "native_inv",
        "op",
    ):
        assert int(row[key]) == 0
    assert row["bf16"] == row["rstd_bf16"]

runs = defaultdict(dict)
for row in read("samples.csv"):
    tp, rank, idx = (int(row[key]) for key in ("tp", "rank", "idx"))
    assert row["match"] == "True"
    assert int(row["arm"]) == (0, 1, 1, 0)[idx % 4]
    key = row["mode"], tp, int(row["h"]), int(row["w"]), idx
    assert rank not in runs[key]
    runs[key][rank] = float(row["ms"])

samples = defaultdict(lambda: ([], []))
for (mode, tp, h, w, idx), ranks in runs.items():
    assert set(ranks) == set(range(tp))
    if idx >= 4:
        samples[mode, tp, h, w][(0, 1, 1, 0)[idx % 4]].append(ranks[0])

for (mode, tp, h, w), (base, new) in samples.items():
    assert len(base) == len(new) == (20 if 2704 <= h * w < 3072 else 6)
    a, b = median(base), median(new)
    print(f"{mode} TP{tp} {h}x{w}  {a:.2f} -> {b:.2f} ms  change {b / a - 1:+.1%}")

assert len(samples) == 40
assert sum(len(ranks) for ranks in runs.values()) == 6600
second = list(read("second-group.csv"))
assert len(second) == 3200
assert all(row["match"] == "True" for row in second)
for mode in ("native", "fused"):
    for key in ("52x52", "53x53", "54x54", "55x55", "48x63"):
        ref, new = ([], [])
        for r in second:
            if (
                r["mode"] == mode
                and r["key"] == key
                and r["rank"] == "0"
                and int(r["idx"]) >= 4
            ):
                (ref, new)[int(r["arm"])].append(float(r["ms"]))
        assert len(ref) == len(new) == 12
        print("Second TP8", mode, key, f"{median(new) / median(ref) - 1:+.1%}")

checks = list(read("graphs.csv"))
assert len(checks) == 560
assert all(r["match"] == "True" for r in checks)
for arm in ("0", "1"):
    windows = [r for r in read("profile.csv") if r["arm"] == arm]
    assert len(windows) == 3
    for key in ("attention_ms", "projection_ms", "rms_ms", "comm_ms"):
        print(arm, key, round(median(float(r[key]) for r in windows), 4))
