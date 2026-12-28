"""Recompute the measurements in the issue, ignoring the C warmup requests."""

import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import median


def rows(path):
    return list(map(json.loads, path.read_text(encoding="utf8").splitlines()))


def summary(p):
    tag = "p8" if p.name == "records" else "p" + p.name[3:]
    samples = rows(p / (tag + ".samples"))
    # The server writes its timestamps in UTC. Use the first full second after readiness.
    ready = next(
        line[1:20]
        for line in (p / (tag + ".events")).read_text().splitlines()
        if "ready to roll" in line
    )
    start = datetime.fromisoformat(ready + "+00:00").timestamp() + 1
    serving = [(t, m) for t, m in samples if t >= start]
    print(
        p,
        "samples",
        len(samples),
        "min free MiB (full log)",
        [98304 - max(x) for x in zip(*(m for _, m in samples))],
    )
    print(
        "serving samples",
        len(serving),
        "min free MiB (serving)",
        [98304 - max(x) for x in zip(*(m for _, m in serving))],
    )
    a = [
        r
        for k in ["smoke", "order", "stress", "chunk"]
        for r in rows(p / (k + ".jsonl"))
    ]
    assert len(a) == 117
    print("functional", sum(r["ok"] for r in a), sum(r["finish"] == "stop" for r in a))
    runs = rows(p / "bench1.jsonl") + rows(p / "bench2.jsonl")
    assert len(runs) == 6
    for x in runs:
        assert len(x["rows"]) == x["n"] == 24
        assert all(
            r["finish"] == "length" and r["output"] == 32 and r["cached"] == 0
            for r in x["rows"]
        )
        print(
            x["case"],
            x["c"],
            "TTFT",
            round(median(r["ttft_ms"] for r in x["rows"]), 2),
            "output/s",
            round(32 * x["n"] / x["seconds"], 2),
        )
    print("sequential aggregate", round(32 * 144 / sum(x["seconds"] for x in runs), 2))
    return a


if __name__ == "__main__":
    first = None
    for path in sys.argv[1:]:
        a = summary(Path(path))
        if first is None:
            first = a
        for old, new in zip(first, a, strict=True):
            for field in ("expected", "name", "tag", "digest", "index"):
                assert old.get(field) == new.get(field)
        print(
            "changed correctness vs first run",
            sum(x["ok"] != y["ok"] for x, y in zip(first, a)),
        )
