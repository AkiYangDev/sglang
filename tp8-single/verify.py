import csv
import statistics
from collections import defaultdict
from pathlib import Path


def rows(fn):
    with (Path(__file__).parent / fn).open() as file:
        yield from csv.DictReader(file)


def key(x):
    return int(x["rank"]), x["key"], int(x["arm"])


def verify():
    groups = defaultdict(list)
    for r in rows("samples.csv"):
        g = groups[key(r)]
        assert int(r["diff"]) == 0
        assert int(r["rep"]) == len(g)
        assert int(r["graph"]) == int(int(r["arm"]) in (2, 3) and len(g) >= 6)
        g.append(float(r["ms"]))
    wanted = {
        (rank, case, arm)
        for rank in range(8)
        for case in ("cat", "dog", "png", "sm", "r48", "med", "odd", "r52")
        for arm in range(5 if case in ("r48", "med", "odd") else 4)
    }
    assert set(groups) == wanted
    for r in rows("summary.csv"):
        a = groups.pop(key(r))
        assert len(a) == 48
        assert float(r["p50_ms"]) == statistics.median(a[8:])
        assert float(r["p95_ms"]) == sorted(a[8:])[37]
        assert float(r["mean_all_ms"]) == statistics.mean(a)
        assert float(r["call7_ms"]) == a[6]
    assert not groups
    print("Verified 13,440 TP8 rank samples in 280 groups.")


def candidate():
    groups = defaultdict(list)
    for r in rows("candidate-samples.csv"):
        g = groups[key(r)]
        assert int(r["diff"]) == 0
        assert int(r["rep"]) == len(g)
        assert int(r["graph"]) == int(int(r["arm"]) in (2, 3) and len(g) >= 6)
        g.append(float(r["ms"]))
    wanted = {
        (rank, case, arm)
        for rank in range(8)
        for case in ("cat", "r47", "r48", "med", "odd", "r52")
        for arm in range(4)
    }
    assert set(groups) == wanted
    for r in rows("candidate-summary.csv"):
        a = groups.pop(key(r))
        assert len(a) == 48
        assert float(r["p50_ms"]) == statistics.median(a[8:])
        assert float(r["p95_ms"]) == sorted(a[8:])[37]
        assert float(r["mean_all_ms"]) == statistics.mean(a)
        assert float(r["call7_ms"]) == a[6]
    assert not groups
    print("Verified 9,216 TP8 candidate samples in 192 groups.")


if __name__ == "__main__":
    verify()
    candidate()
    s = list(rows("sweep.csv"))
    assert [int(x["patches"]) for x in s] == list(range(2304, 2704))
    assert all(
        int(x["tp"]) == 8 and int(x["fia_diff"]) == int(x["up_diff"]) == 0 for x in s
    )
    print("Verified 400 isolated attention and projection cases.")
