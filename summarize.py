"""Reduce 12 paired trials per shape using the slowest rank for each arm."""

import json
import sys
from pathlib import Path
from statistics import median


def summarize(tag):
    ranks = [
        [json.loads(line) for line in Path(f"{tag}-{i}.jsonl").read_text().splitlines()]
        for i in range(8)
    ]
    assert all([r["n"] for r in rank] == [1, 16, 64, 256, 1024, 4096] for rank in ranks)
    for sample in zip(*ranks):
        for name in sample[0]["times"]:
            assert all(len(item["times"][name]) == 12 for item in sample)
            pairs = [
                [max(r["times"][name][i][j] for r in sample) for j in (0, 1)]
                for i in range(12)
            ]
            a, b = map(median, zip(*pairs))
            print(
                f"{tag:<10} {name:<6} {sample[0]['n']:4} {a:8.2f} {b:8.2f} {100 * (1 - b / a):+6.2f}% {sum(x > y for x, y in pairs):2}/12"
            )
    for metric in ("cos", "rel_l2"):
        scores = [s["metrics"][metric] for rank in ranks for s in rank]
        print(tag, metric, round(min(scores), 6), round(max(scores), 6))


for name in sys.argv[1:]:
    summarize(name)
