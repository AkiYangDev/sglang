"""Attribute client wall time using the markers recorded by instrument.py."""

import json
import re
import sys
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import median


def report(path):
    batch = json.loads(path.read_text())
    folder = path.parent
    rows = batch["rows"]
    t0 = min(r["start"] for r in rows)
    end = max(r["end"] for r in rows)
    stamps = []
    for line in (folder / "peak0.tsv").read_text().splitlines():
        ts, _, mode, *_ = line.split()
        if mode == "EXTEND" and t0 < float(ts) < end:
            stamps.append(float(ts))
    assert stamps and len(stamps) % len(rows) == 0
    clock = datetime.fromtimestamp(t0, UTC)
    times = re.findall(
        r"W(\d{4} \d\d:\d\d:\d\d\.\d+)", (folder / "allocator.txt").read_text()
    )
    warnings = 0
    for raw in times:
        when = datetime.strptime(f"{clock.year}{raw}", "%Y%m%d %H:%M:%S.%f")
        warnings += t0 <= when.replace(tzinfo=UTC).timestamp() <= end
    gaps = [1000 * (b - a) for a, b in pairwise(stamps)]
    print(
        path.stem,
        "EXTEND",
        len(stamps),
        "median_gap_ms",
        round(median(gaps), 2),
        "to_last_s",
        round(stamps[-1] - t0, 2),
        "tail_s",
        round(end - stamps[-1], 2),
        "last_marker_to_last_first_token_s",
        round(max(r["start"] + r["ttft_ms"] / 1000 for r in rows) - stamps[-1], 2),
        "OOM_warnings",
        warnings,
    )


for case in sys.argv[1:]:
    report(Path(case))
