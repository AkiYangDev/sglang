"""Compare device samples with outstanding client requests in the four-device run."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = 128


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def snapshots():
    origin = json.loads((ROOT / "steady.json").read_text())["start"]
    requests = []
    for row in read_rows("requests.csv"):
        length = int(row["prompt"]) + int(row["target"])
        slots = ((length + PAGE - 1) // PAGE) * PAGE
        requests.append((float(row["start"]), float(row["end"]), slots))

    for row in read_rows("hbm.csv"):
        elapsed = float(row["elapsed"])
        now = origin + elapsed
        active = [n for start, end, n in requests if start <= now < end]
        hbm = tuple(int(row[f"npu{i}"]) for i in range(4))
        yield elapsed, hbm, len(active), sum(active)


if __name__ == "__main__":
    rows = list(read_rows("requests.csv"))
    samples = list(snapshots())
    print("requests", len(rows), "output", sum(int(r["output"]) for r in rows))
    print("samples", len(samples), "in_flight", sorted({n for _, _, n, _ in samples}))
    for i in range(4):
        values = [hbm[i] for _, hbm, _, _ in samples]
        print(f"NPU{i} MiB  min {min(values)}  max {max(values)}")
    for func in (min, max):
        t, _, _, total = func(samples, key=lambda s: s[3])
        print(f"{func.__name__} planned slots {total:5d}  at {t:.3f} s")
