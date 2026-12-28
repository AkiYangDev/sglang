"""Summarize TP1 calls in arrival order. Positive savings favor replay."""

import csv
from itertools import accumulate
from pathlib import Path
from statistics import median

GRIDS = ("34x46", "46x34", "48x48")
DEVICES = ("950DT", "910C")
MODES = ("native", "fused", "replay")


def load():
    result = {}
    with Path(__file__).with_name("calls.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = r["device"], r["grid"], r["mode"]
            times = result.setdefault(key, [])
            if int(r["call"]) != len(times) + 1:
                raise ValueError(f"Missing or out-of-order call in {key}")
            times.append(int(r["us"]))
    for device in DEVICES:
        for grid in GRIDS:
            for mode in MODES:
                if len(result[device, grid, mode]) != 25:
                    raise ValueError((device, grid, mode))
    return result


def cumulative(fused, replay):
    return list(accumulate(a - b for a, b in zip(fused, replay)))


def report(data):
    print("Time in ms. Saved = fused - replay.")
    for device in DEVICES:
        print(device, "  grid    fused    replay    saved")
        all_calls = {mode: [] for mode in MODES}
        for grid in GRIDS:
            for mode in MODES:
                all_calls[mode].extend(data[device, grid, mode])
            a = data[device, grid, "fused"]
            b = data[device, grid, "replay"]
            print(f"       {grid} {sum(a)/1000:8.3f} {sum(b)/1000:8.3f} "
                  f"{cumulative(a, b)[-1]/1000:+8.3f}")
        a, b = (sum(all_calls[m]) / 1000 for m in ("fused", "replay"))
        print(f"       total {a:8.3f} {b:8.3f} {a-b:+8.3f}")
    a, b = (data["950DT", "34x46", m] for m in ("fused", "replay"))
    delta = cumulative(a, b)
    print("950DT 34x46, cumulative savings (ms)")
    for n in (3, 16, 17, 25):
        print(f"n={n:2d} {delta[n-1]/1000:+8.3f}")
    print("48x48, median of calls 6-25 (ms)")
    for device in DEVICES:
        for mode in ("fused", "replay"):
            p50 = median(data[device, "48x48", mode][5:]) / 1000
            print(f"{device:5} {mode:6} {p50:.4f}")


if __name__ == "__main__":
    report(load())
