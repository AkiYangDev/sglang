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
    if case in ("cat", "dog", "odd", "tiny", "large", "pair", "triple"):
        gains[run, tp].append(delta)
for key, values in gains.items():
    assert len(values) == 7
    print(key, "with resizing", sum(v > 0 for v in values), "of", len(values),
          f"median reduction {median(values):.2%}")

windows = defaultdict(dict)
for row in read("operators"):
    windows[int(row["run"]), row["marker"]][row["op"]] = (
        int(row["count"]), float(row["summed_ms"])
    )
intervals = defaultdict(list)
for row in read("preprocess"):
    run, marker = int(row["run"]), row["marker"]
    arm = marker.split("_")[1]
    ops = windows[run, marker]
    assert ops["FusedInferAttentionScore"][0] == 32
    if arm == "1":
        assert ops["_resample_rows_kernel"][0] == 2
    intervals[run, arm].append(float(row["elapsed_ms"]))
for key, sample in sorted(intervals.items()):
    assert len(sample) == 3
    print(key, "device preprocessing", round(median(sample), 4), "ms")
