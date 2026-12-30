"""Measure start and end skew at Prefill step boundaries from kernel_details.csv."""

import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

with open("step-boundaries.csv", "w", newline="") as target:
    out = csv.writer(target)
    out.writerow(
        ["run", "occurrence", "rank", "since_first_us", "duration_us", "end_us"]
    )
    for name in sys.argv[1:]:
        folder = Path(name)
        stats = json.loads((folder / (name + "-stats.json")).read_text())["prefill"]
        identities = {v["csv_sha256"]: int(k) for k, v in stats.items()}
        rows = {}
        for p in (folder / ("prof-" + name)).rglob("kernel_details.csv"):
            rank = identities.get(hashlib.sha256(p.read_bytes()).hexdigest())
            if rank is None:
                continue
            stream = stats[str(rank)]
            with p.open(encoding="utf-8-sig") as f:
                ops = [
                    r
                    for r in csv.DictReader(f)
                    if "mega_moe" in r["Type"].lower() or r["Type"] == "MegaMoe"
                ]
            ops.sort(key=lambda r: Decimal(r["Start Time(us)"]))
            for i, (left, mid, _) in enumerate(stream["indices"]):
                duration = Decimal(ops[i]["Duration(us)"])
                assert float(duration) == stream["dur"][i][mid - left - 1]
                rows[i, rank] = Decimal(ops[i]["Start Time(us)"]), duration
        assert len(rows) == 8 * 160
        for i in (0, 39, 40, 41, 79, 80, 81, 119, 120, 121):
            group = [rows[i, rank] for rank in range(8)]
            start = min(t for t, _ in group)
            for rank, (t, d) in enumerate(group):
                out.writerow([name, i + 1, rank, t - start, d, t - start + d])
