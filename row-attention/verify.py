"""Recompute the rank-zero latency table and verify exact-match flags."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path(__file__).parent


def read(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


times = defaultdict(list)
checks = 0
for sample in read("samples.csv"):
    assert sample["match"] == "True"
    checks += 1
    if int(sample["rank"]) == 0 and int(sample["idx"]) >= 4:
        key = (sample["mode"], sample["tp"], sample["key"], sample["arm"])
        times[key].append(float(sample["ms"]))

for row in read("summary.csv"):
    key = (row["mode"], row["tp"], row["grid"])
    medians = []
    for arm, field in enumerate(("before", "after")):
        values = sorted(times.pop((*key, str(arm))))
        assert len(values) == int(row["samples"])
        p95 = values[math.ceil(len(values) * 0.95) - 1]
        assert round(p95, 3) == float(row["p95_" + field])
        medians.append(statistics.median(values))
        assert round(medians[-1], 3) == float(row[field])
    saving = 100 * (1 - medians[1] / medians[0])
    assert round(saving, 2) == float(row["saving_pct"])
    print(*key, *map(lambda ms: round(ms, 3), medians), round(saving, 2))

assert not times
graphs = read("graphs.csv")
assert all(x["match"] == "True" for x in graphs)
print("Exact rank checks", checks, "eager and", len(graphs), "graph-enabled")
