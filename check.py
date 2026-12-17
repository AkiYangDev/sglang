"""Recompute the two rows in the issue from the archived request times."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).parent
with (root / "timestamps.csv").open() as f:
    rows = [(float(r["start"]), float(r["first"]), float(r["end"]), int(r["stable"]))
            for r in csv.DictReader(f)]
assert len(rows) == 2048
events = sorted((time, sign) for s, _, e, _ in rows for time, sign in ((s, 1), (e, -1)))
active = 0
full = []
for timestamp, change in events:
    active += change
    if active == 512:
        full.append(timestamp)
left, right = full[1], full[-1]
assert all(flag == (left <= s <= right) for s, _, _, flag in rows)
stable = [r for r in rows if r[-1]]
print("stage     count  seconds    TTFT_ms   TPOT_ms    E2E_ms   tok/s    tok/s/card")
for stage, requests, seconds in [
    ("stable", stable, right - left),
    ("whole", rows, events[-1][0] - events[0][0]),
]:
    ttft = mean(t - s for s, t, e, _ in requests) * 1000
    tpot = mean(e - t for s, t, e, _ in requests) * 1000 / 1023
    e2e = mean(e - s for s, t, e, _ in requests) * 1000
    throughput = len(requests) * 1024 / seconds
    print(f"{stage:8} {len(requests):6} {seconds:8.3f} {ttft:10.1f} {tpot:9.1f} "
          f"{e2e:9.1f} {throughput:9.2f} {throughput / 8:9.2f}")
