"""Recompute full-pass timing and file timestamp coverage. Use Python 3.10+."""
import csv


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compile_coverage(name):
    intervals = read_csv(name + "-jit.csv")
    end = length = 0.0
    for item in sorted(intervals, key=lambda x: float(x["source_write_ms"])):
        a = float(item["source_write_ms"])
        b = float(item["binary_write_ms"])
        assert a <= b
        length += max(0.0, b - max(end, a))
        end = max(end, b)
    return len(intervals), length / 1000


def timeline(name):
    rows = read_csv(name + "-rows.csv")
    assert len(rows) == 1024
    start = min(float(x["start"]) for x in rows)
    first = sorted(float(x["start"]) - start + float(x["ttft_ms"]) / 1000 for x in rows)
    done = sorted(float(x["end"]) - start for x in rows)
    n, seconds = compile_coverage(name)
    print(f"{name:12s} first256={first[255]:.3f} done256={done[255]:.3f} "
          f"remaining={done[-1] - done[255]:.3f} elapsed={done[-1]:.3f} "
          f"files={n} coverage={seconds:.3f}")


for result in read_csv("results.csv"):
    timeline(result["run"])
