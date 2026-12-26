from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median


def read(name):
    with Path(__file__).with_name(name + ".csv").open() as source:
        yield from DictReader(source)


times = defaultdict(lambda: defaultdict(list))
for row in read("samples"):
    if row["rank"] == "0":
        key = int(row["run"]), int(row["tp"]), row["case"]
        times[key][row["variant"]].append(float(row["total_ms"]))

assert len(times) == 2 * 3 * 13
gains = defaultdict(list)
for row in read("rank0"):
    run, tp, case = int(row["run"]), int(row["tp"]), row["case"]
    arms = times[run, tp, case]
    for arm in ("before", "after"):
        assert len(arms[arm]) == int(row["n_per_arm"])
        assert median(arms[arm]) == float(row[arm + "_ms"])
    before, after = map(median, (arms["before"], arms["after"]))
    delta = 1 - after / before
    print(run, tp, case, f"{before:.3f} -> {after:.3f} ms ({delta:.2%})")
    if tp in (4, 8) and case not in ("pair", "edge", "large", "triple"):
        gains[run, tp].append(delta)
for key, values in gains.items():
    assert len(values) == 9
    print(key, "small grids", sum(v > 0 for v in values), "of", len(values),
          f"median reduction {median(values):.2%}")

windows = defaultdict(dict)
for row in read("operators"):
    windows[int(row["run"]), row["marker"]][row["op"]] = (
        int(row["count"]), float(row["summed_ms"])
    )
for run in (1, 2):
    for arm in (0, 1):
        totals = []
        for i in range(3):
            ops = windows[run, f"native_{arm}_{i}"]
            assert ops["FusedInferAttentionScore"][0] == 32
            if run == 1:
                assert ops["TensorMove"][0] == (2 if arm else 66)
                totals.append(ops["TensorMove"][1])
            else:
                count, duration = ops.get("MatMulV3", (0, 0))
                assert count == (0 if arm else 32)
                assert ops["GroupedMatmul"][0] == (128 if arm else 96)
                totals.append(duration + ops["GroupedMatmul"][1])
        print(run, arm, "selected task sums", round(median(totals), 4), "ms")
