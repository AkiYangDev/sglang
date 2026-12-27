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

print("Workspace only. A = allocate gather output, B = reuse the first normalized grid")
print("run,grid,A median,B median,A allocations,B allocations,A peak MiB,B peak MiB")
for trial, ranks in json.loads((root / "workspace.json").read_text()).items():
    if trial == "reverse8":
        continue
    for label in ["aligned", "uneven", "mixed"]:
        a, b, c, d = [
            ranks["0"][f"{label}-{i}-{mode}"] for i, mode in enumerate("ABBA")
        ]
        print(
            trial,
            label,
            f"{median(a['times'][6:] + d['times'][6:]):.2f}",
            f"{median(b['times'][6:] + c['times'][6:]):.2f}",
            a["allocations"] + d["allocations"],
            b["allocations"] + c["allocations"],
            f"{max(a['peak'], d['peak']) / 1048576:.2f}",
            f"{max(b['peak'], c['peak']) / 1048576:.2f}",
            sep=",",
        )

print("Longer TP8 eager run. BAAB followed by ABBA, calls 7-32 per block")
repeat = json.loads((root / "workspace.json").read_text())["reverse8"]["0"]
for label in ["aligned", "uneven", "mixed"]:
    samples = {"A": [], "B": []}
    blocks = []
    for i, mode in enumerate("BAABABBA"):
        t = repeat[f"{label}-{i}-{mode}"]["times"][6:]
        samples[mode].extend(t)
        blocks.append(f"{mode} {median(t):.2f}")
    print(label, *(f"{median(t):.2f}" for t in samples.values()), *blocks, sep=",")

print("Alternating calls in eager mode. A median, B median, paired B minus A (ms)")
for trial, ranks in json.loads((root / "paired.json").read_text()).items():
    for label, t in ranks["0"].items():
        samples = t[8:]
        before = samples[0::4] + samples[3::4]
        after = samples[1::4] + samples[2::4]
        diff = [y - x for x, y in zip(before, after, strict=True)]
        print(
            trial,
            label,
            f"{median(before):.3f}",
            f"{median(after):.3f}",
            f"{median(diff):+.3f}",
            sum(x < 0 for x in diff),
            len(diff),
            sep=",",
        )
