"""Summarize all completed client windows and device samples, including timeouts."""

import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import median


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


for directory in sys.argv[1:]:
    p = Path(directory)
    tag = p.name
    samples = read(p / (tag + ".samples"))
    ready = next(
        (
            s[1:20]
            for s in (p / (tag + ".events")).read_text().splitlines()
            if "ready to roll" in s
        ),
        None,
    )
    if not ready:
        print(tag, "not ready")
        continue
    t0 = datetime.fromisoformat(ready + "+00:00").timestamp() + 1
    used = [m for t, m in samples if t >= t0]
    print(tag, "min free MiB", [98304 - max(a) for a in zip(*used)])
    trace = p / "trace84.jsonl"
    if trace.exists():
        start = read(trace)[0]["rows"][0]["start"]
        regular = [m for t, m in samples if t0 <= t < start]
        print("before memory trace", [98304 - max(a) for a in zip(*regular)])
    for f in sorted(p.glob("peak*.tsv")):
        data = [line.split() for line in f.read_text().splitlines()]
        print(
            f.name,
            "peak alloc/reserved, min free (MiB)",
            *(
                round(fn(int(r[i]) for r in data) / 2**20, 1)
                for fn, i in ((max, 5), (max, 6), (min, 7))
            ),
        )
    print(
        "set | case | target | out | passed/c | min/max TTFT ms | median TPOT ms | tok/s"
    )
    for f in sorted(p.glob("*.jsonl")):
        records = read(f)
        if not records:
            continue
        if "rows" not in records[0]:
            print(
                f.stem,
                "functional",
                sum(bool(r["ok"]) for r in records),
                "/",
                len(records),
            )
            continue
        for b in records:
            rows = b["rows"]
            assert len(rows) == b["c"]
            ok = [
                r
                for r in rows
                if r.get("finish") == "length"
                and r["output"] == b["limit"]
                and r["cached"] == 0
                and (not b["target"] or r["prompt"] == b["target"])
            ]
            ttft = [r["ttft_ms"] for r in ok]
            print(
                f.stem,
                b["case"],
                b["target"] or rows[0].get("prompt"),
                b["limit"],
                f"{len(ok)}/{len(rows)}",
                *(
                    [
                        round(min(ttft)),
                        round(max(ttft)),
                        round(median(r["tpot_ms"] for r in ok), 2),
                        round(sum(r["output"] for r in ok) / b["seconds"], 2),
                    ]
                    if ttft
                    else [rows[0].get("error", "mismatch")]
                ),
            )
