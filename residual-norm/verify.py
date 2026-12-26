from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median


def rows(name):
    with Path(__file__).with_name(name + ".csv").open() as source:
        yield from DictReader(source)


timings = defaultdict(lambda: defaultdict(list))
for source in ("tp1", "samples"):
    for row in rows(source):
        if row.get("rank", "0") == "0":
            key = int(row.get("tp", "1")), row["case"]
            timings[key][row["variant"]].append(float(row["total_ms"]))
assert len(timings) == 49
for key, arms in sorted(timings.items()):
    assert len(arms["before"]) == len(arms["after"])
    old, new = map(median, (arms["before"], arms["after"]))
    print(*key, len(arms["after"]), f"{old:.3f} -> {new:.3f} ms ({1-new/old:.1%})")


windows = defaultdict(dict)
for row in rows("operators"):
    windows[row["marker"]][row["op"]] = (int(row["count"]), float(row["summed_ms"]))
for arm in (0, 1):
    times = []
    for i in range(3):
        window = windows[f"native_{arm}_{i}"]
        assert window["FusedInferAttentionScore"][0] == 32
        assert window["ReduceMean"][0] == (1 if arm else 65)
        if arm:
            assert window["_add_rmsnorm_kernel"][0] == 64
        else:
            assert window["_add_square_kernel"][0] == window["_scale_kernel"][0] == 64
        times.append(sum(val for op, (_, val) in window.items()
                         if op in {"ReduceMean", "_add_square_kernel",
                                   "_scale_kernel", "_add_rmsnorm_kernel"}))
    print("norm tasks incl. first mean", arm, round(median(times), 4), "ms")
