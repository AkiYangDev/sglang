"""Print synchronized rank 0 latencies in milliseconds. Python standard library only."""

import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
samples = json.loads((root / "samples.json").read_text())
print("1214 checkpoint, BF16 vision. A = repeat + AllToAll, B = uneven AllGather")
print("run,grid,A median,B median,latency reduction (%),A1,B1,B2,A2")
for trial, ranks in samples.items():
    for label in ["aligned", "uneven", "mixed"]:
        arms = [
            ranks["0"][f"{label}-{i}-{mode}"]["times"][6:]
            for i, mode in enumerate("ABBA")
        ]
        a = median(arms[0] + arms[3])
        b = median(arms[1] + arms[2])
        print(
            trial,
            label,
            f"{a:.2f}",
            f"{b:.2f}",
            f"{100 * (1 - b / a):.1f}",
            *(f"{median(arm):.2f}" for arm in arms),
            sep=",",
        )

for path in ("fresh.json", "first.json"):
    print(path, "fresh process")
    print("run,grid,first call,first 16 calls total,median 7-16")
    for trial, ranks in json.loads((root / path).read_text()).items():
        for label, row in ranks["0"].items():
            t = row["times"]
            if len(t) == 16:
                print(
                    trial,
                    label,
                    f"{t[0]:.2f}",
                    f"{sum(t):.2f}",
                    f"{median(t[6:]):.2f}",
                    sep=",",
                )
