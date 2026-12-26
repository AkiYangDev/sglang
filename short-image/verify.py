import csv
from pathlib import Path
from statistics import mean, median
from math import ceil
from collections import defaultdict

root = Path(__file__).parent


def read(name):
    with (root / name).open() as f:
        yield from csv.DictReader(f)


def key(r):
    return tuple(r[n] for n in ("tp", "rank", "case", "arm"))


groups = defaultdict(list)
for row in read("samples.csv"):
    a = groups[key(row)]
    assert int(row["rep"]) == len(a) and int(row["diff"]) == 0
    a.append(float(row["ms"]))
assert len(groups) == 120
seen = set()
for r in read("summary.csv"):
    a = groups[key(r)]
    seen.add(key(r))
    assert len(a) == 48
    for k, v in [
        ("p50_ms", median(a[8:])),
        ("p95_ms", sorted(a[8:])[ceil(0.95 * 40) - 1]),
        ("mean_all_ms", mean(a)),
        ("call7_ms", a[6]),
    ]:
        assert float(r[k]) == v
assert seen == set(groups)
s = list(read("projection-and-attention.csv"))
assert all(int(r["attention_diffs"]) == int(r["up_projection_diffs"]) == 0 for r in s)
for tp, low in [(2, 1521), (4, 2304)]:
    assert [int(r["patches"]) for r in s if int(r["tp"]) == tp] == list(
        range(low, 2704)
    )
print("Verified 5760 rank samples and 1583 length/TP checks.")
