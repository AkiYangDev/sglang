"""Pair the client wall-clock window with periodic rank-0 decode log samples."""

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import median


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def decode_samples(events):
    for line in events.read_text().splitlines():
        if "Decode batch" not in line:
            continue
        running = int(re.search(r"#running-req: (\d+)", line)[1])
        queued = int(re.search(r"#queue-req: (\d+)", line)[1])
        yield datetime.fromisoformat(line[1:20] + "+00:00").timestamp(), running, queued


def report(file):
    p = Path(file)
    samples = list(decode_samples(p.parent / (p.parent.name + ".events")))
    devices = load(p.parent / (p.parent.name + ".samples"))
    for test in load(p):
        rows = test["rows"]
        good = [
            r
            for r in rows
            if "error" not in r
            and r["prompt"] == test["target"]
            and r["cached"] == 0
            and r["output"] == test["limit"]
            and r["finish"] == "length"
        ]
        if not good or len(good) != test["c"]:
            print(p.name, "incomplete", len(good), "/", test["c"])
            continue
        start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
        # A server timestamp is the start of a second. Exclude partial seconds.
        matches = [(n, q) for t, n, q in samples if start <= t and t + 1 <= end]
        # The physical device has 96 GiB. The holder counts as used memory.
        free = [96 * 1024 - max(used) for t, used in devices if start <= t <= end]
        nmin = min((n for n, q in matches), default=None)
        nmax = max((n for n, q in matches), default=None)
        qmax = max((q for n, q in matches), default=None)
        first = sorted(round(r["ttft_ms"]) for r in rows)
        print(
            p.stem,
            test["case"],
            test["target"],
            test["limit"],
            len(rows),
            nmin,
            nmax,
            qmax,
            len(matches),
            min(free, default=None),
            round((max(r["start"] for r in rows) - start) * 1000, 2),
            first,
            round(median(r["ttft_ms"] for r in rows), 2),
            round(median(r["e2e_ms"] for r in rows), 2),
            round(median(r["tpot_ms"] for r in rows), 2),
            round(test["seconds"], 3),
            round(sum(r["output"] for r in rows) / test["seconds"], 2),
        )


if __name__ == "__main__":
    print(
        "run case input output C min_running max_running max_queued samples "
        "min_free_MiB submit_span_ms sorted_TTFT_ms TTFT50_ms E2E50_ms TPOT50_ms "
        "seconds output/s"
    )
    for file in sys.argv[1:]:
        report(file)
