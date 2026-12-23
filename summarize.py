"""Recompute all T4 timings from the unrounded wall-clock samples."""
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles

labels = {"cat": "Cat", "dog": "Dog", "large": "Large JPEG", "pair": "Cat + dog", "mixed": "All three"}


def savings(a, b):
    return 100 * (1 - b / a)


def bounds(data, ref):
    rng = Random(60711)
    values = []
    for _ in range(5000):
        x = y = 0
        for rows in data.values():
            for i in rng.choices(range(len(rows[0])), k=len(rows[0])):
                x += rows[ref][i][-1]
                y += rows[1][i][-1]
        values.append(savings(x, y))
    ci = quantiles(values, n=40, method="inclusive")
    return f"[{ci[0]:+.2f}%, {ci[-1]:+.2f}%]"


def p95(samples):
    return quantiles(samples, n=100, method="inclusive")[94]


def summarize(name, samples):
    data = json.loads(Path(name + ".json").read_text())
    if len(next(iter(data.values()))) != 3:
        return
    columns = ["| Input | P50, base / patch | P95, base / patch | Parent (s) | Packing only (s) | Patch (s) | Saved vs parent | Saved vs packing only |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    totals = [0, 0, 0]
    for case, rows in data.items():
        base, stage, pack = [[v[-1] for v in arm] for arm in rows]
        for i, arm in enumerate(rows):
            assert len(arm) == samples
            observed = list(zip(*arm))
            stats = [median(col) for col in observed] + [p95(observed[-1])]
            line = " ".join(f"{x:8.3f}" for x in stats)
            assert line in Path(name + ".log").read_text(), line
            totals[i] += sum(observed[-1])
        columns.append(f"| {labels[case]} | {median(base):.3f} / {median(stage):.3f} | {p95(base):.3f} / {p95(stage):.3f} | {sum(base)/1000:.3f} | {sum(pack)/1000:.3f} | {sum(stage)/1000:.3f} | {savings(sum(base),sum(stage)):+.2f}% | {savings(sum(pack),sum(stage)):+.2f}% |")
    a, b, c = totals
    columns.append(f"| **Total** | | | **{a/1000:.3f}** | **{c/1000:.3f}** | **{b/1000:.3f}** | **{savings(a,b):+.2f}%** | **{savings(c,b):+.2f}%** |")
    print(name, "\n".join(columns), sep="\n")
    Path(name+"-table.md").write_text("\n".join(columns))
    for what, part in (("all", data), ("dog", {"dog": data["dog"]})):
        print(what, "95% paired bootstrap, saved vs parent", bounds(part, 0), "vs packing only", bounds(part, 2))


for name, n in (("net_single", 60), ("net_multi", 30)):
    if Path(name + ".json").exists():
        summarize(name, n)
