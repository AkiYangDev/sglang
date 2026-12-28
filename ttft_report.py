"""Reproduce client timing and per-rank host gaps. Python 3.9+, standard library."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
POLICIES = ("sg-default", "sg")


def read_rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_requests():
    groups = defaultdict(list)
    for r in read_rows("ttft-requests.csv"):
        times = [float(r[f"content_{i}_ms"]) for i in range(1, 17)]
        assert len(times) == int(r["output"]) == 16
        assert times == sorted(times) and times[-1] <= float(r["e2e_ms"])
        groups[r["case"], int(r["concurrency"]), r["policy"]].append((r, times))
    return groups


def metrics(rows):
    # The window belongs to the whole run and repeats on every request in it.
    windows = {}
    for r, _ in rows:
        seconds = float(r["window_s"])
        assert windows.setdefault(r["run"], seconds) == seconds
    ttft = sorted(t[0] for r, t in rows)
    return (
        median(ttft),
        ttft[math.ceil(len(rows) * 0.95) - 1],
        median(t[1] for r, t in rows),
        median(t[1] - t[0] for r, t in rows),
        median((t[-1] - t[0]) / (int(r["output"]) - 1) for r, t in rows),
        median((t[-1] - t[1]) / (len(t) - 2) for _, t in rows),
        median(float(r["e2e_ms"]) for r, t in rows),
        sum(int(r["output"]) for r, t in rows) / sum(windows.values()),
    )


if __name__ == "__main__":
    groups = load_requests()
    print("Times in ms. Medians except TTFT95. Throughput in output tokens/s.")
    print("case       C policy        N     TTFT   TTFT95   second    gap12     TPOT   after2      E2E    tok/s")
    for case, c, policy in sorted(groups):
        rows = groups[case, c, policy]
        print(f"{case:10} {c} {policy:11} {len(rows):3}", *(f"{v:8.2f}" for v in metrics(rows)))

    print("First local prefill per rank, separate profiling run")
    for policy in POLICIES:
        rows = [r for r in read_rows("ttft-ranks.csv") if r["policy"] == policy]
        first = sum(r["step_order"].startswith("EXTEND") for r in rows)
        gap = median(float(r["host_gap_ms"]) for r in rows)
        print(f"{policy:11} EXTEND first: {first}/{len(rows)}, median host gap: {gap:.2f} ms")
