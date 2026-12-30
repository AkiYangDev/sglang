"""Verify published rate, E2E, and profiler calculations without a device or raw prompts."""

import csv
from collections import defaultdict
import hashlib
import json
import random
from pathlib import Path
import statistics
from zipfile import ZipFile


def read(name):
    with Path(name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ok(value, target):
    assert abs(value - float(target)) < 0.00055, (value, target)


hashes = Path("SHA256SUMS").read_text().splitlines()
for line in hashes:
    digest, name = line.split("  ", 1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name

batches = defaultdict(list)
inputs = {}
for row in read("batches.csv"):
    k = (row["prompt"], row["output"], row["seed"])
    assert inputs.setdefault(k, row["inputs_sha256"]) == row["inputs_sha256"]
    batches[(row["run"], *k[:2])].append(row)

for r in read("requests.csv"):
    group = batches[r["run"], r["prompt"], r["output"]]
    assert len(group) == 12 and len(set(b["seed"] for b in group)) == 12
    total = sum(int(b["batch"]) for b in group)
    assert total == int(r["requests"]) == 192
    count = total * int(r["prompt" if r["unit"] == "input" else "output"])
    tps = count / sum(float(b["seconds"]) for b in group)
    ok(tps, r["tok_s"])
    ok(tps / 8, r["per_device"])
    ok(statistics.mean(float(b["e2e_ms"]) for b in group), r["e2e_ms"])

for r in read("operators.csv"):
    tag, phase = r["run"], r["stage"]
    with ZipFile(f"{tag}-all-ranks.zip") as archive:
        stats = json.loads(archive.read(f"{tag}-stats.json"))[phase]
    assert len(stats) == 8
    with ZipFile(f"{tag}-rank0.zip") as archive:
        for name, key in [
            ("kernel_details.csv", "csv_sha256"),
            ("trace_view.json", "trace_sha256"),
        ]:
            path = f"{phase}/{tag}_ascend_pt/ASCEND_PROFILER_OUTPUT/{name}"
            assert hashlib.sha256(archive.read(path)).hexdigest() == stats["0"][key]
    spans = [s for rank in stats.values() for s in rank["spans"]]
    kernels = [
        ds[i - a - 1]
        for rank in stats.values()
        for ds, (a, i, b) in zip(rank["dur"], rank["indices"])
    ]
    assert len(spans) == len(kernels) == int(r["count"])
    ok(statistics.mean(spans), r["mean_span_us"])
    ok(statistics.median(spans), r["median_span_us"])
    ok(statistics.mean(kernels), r["mean_kernel_us"])
    ok(statistics.mean(spans) - statistics.mean(kernels), r["mean_other_us"])

if Path("extended.csv").exists():
    additional = defaultdict(dict)
    for b in read("extended.csv"):
        additional[b["run"]][int(b["seed"])] = b
    left, right = additional.values()
    assert set(left) == set(right) and len(left) == 36
    assert all(left[k]["batch_sha256"] == right[k]["batch_sha256"] for k in left)
    assert list(additional) == ["ref2", "stack2"]
    pairs = [
        (float(left[k]["seconds"]), float(right[k]["seconds"])) for k in sorted(left)
    ]
    # Resample matched batches within each input group, preserving the time window.
    rng = random.Random(61681)
    groups = [pairs[i : i + 12] for i in range(0, 36, 12)]
    draws = []
    for _ in range(10000):
        ref, stack = zip(
            *(pair for group in groups for pair in rng.choices(group, k=12))
        )
        draws.append(100 * (sum(ref) / sum(stack) - 1))
    draws.sort()
    print("Paired bootstrap within runs (%):", draws[249], draws[9749])
    for name, items in additional.items():
        print(
            name,
            round(36 * 16 * 128 / sum(float(b["seconds"]) for b in items.values()), 2),
            "output tok/s",
        )

routes = read("same-input-routes.csv")
assert len({r["layer"] for r in routes}) == len(routes) == 40
for field in ("rows", "rounded_equal", "mega_fp32", "same_ids", "explained"):
    print(field, sum(int(r[field]) for r in routes))
controls = read("route-controls.csv")
assert len(controls) == 192
assert all(r["base1"] == r["native"] == r["rounded"] for r in controls)
assert all(r["stack2"] == r["fused"] for r in controls)
for mode in ("native", "fp32", "rounded", "fused"):
    print(
        mode, {t: sum(r[mode] == r[t] for r in controls) for t in ("base1", "stack2")}
    )

print(
    "OK",
    len(hashes),
    "files,",
    len(batches),
    "workloads,",
    len(read("operators.csv")),
    "profile summaries",
)
