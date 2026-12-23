"""Reconcile the published latency samples, raw task times and profiler tables offline."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median
from decimal import Decimal

root = Path(__file__).resolve().parent


def rows(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


data = json.loads((root / "samples.json").read_text())
summary = {(r["run"], r["case"]): r for r in rows("summary.csv")}
ranges = {(r["run"], r["case"]): r for r in rows("ranges.csv")}
counts = Counter()
elapsed = Counter()
total = Counter()
times = Counter()
with gzip.open(root / "tasks.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        pair = r["run"], r["case"]
        key = (*pair, r["op_type"], r["kernel_name"])
        ns = int(r["duration_ns"])
        start = int(r["offset_from_marker_ns"])
        assert 0 <= start <= start + ns <= Decimal(ranges[pair]["marked_ms"]) * 1000000
        counts[key] += 1
        elapsed[key] += ns
        total[pair] += 1
        times[pair] += ns
for r in rows("operators.csv"):
    key = (r["run"], r["case"], r["op_type"], r["kernel"])
    assert counts.pop(key) == int(r["count"])
    assert elapsed.pop(key) == Decimal(r["sum_us"]) * 1000
assert not counts and not elapsed
assert summary.keys() == ranges.keys() == total.keys()
for run, case in ranges:
    ref = data["original"][case]
    d = data[run][case]
    p = run, case
    assert all(d[col] == ref[col] for col in ["inputs", "grid", "rows", "patches"])
    assert (d["output"] == ref["output"]) == (d.get("embed_diff", 0) == 0)
    assert len(d["samples"]) == 20
    assert all(abs(a + b - c) < 1e-6 for a, b, c in d["samples"])
    assert [median(z) for z in zip(*d["samples"])] == d["median"]
    assert sorted(z[2] for z in d["samples"])[18] == float(summary[p]["total_p95_ms"])
    for v, key in zip(d["median"], ["host_p50_ms", "encode_p50_ms", "total_p50_ms"]):
        assert abs(v - float(summary[p][key])) < 1e-6
    assert total[p] == int(ranges[p]["compute_tasks"])
    assert times[p] == Decimal(ranges[p]["sum_compute_ms"]) * 1000000
print(
    f"{len(data)} variants, {len(summary)} ranges, {20 * len(summary)} timed samples, {sum(total.values())} compute tasks OK"
)
