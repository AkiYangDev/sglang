"""Run in the directory of a performance test (bench*.jsonl)."""

import json
import statistics
import sys
from pathlib import Path

for f in sorted(Path(sys.argv[1]).glob("bench*.jsonl")):
    for line in f.read_text().splitlines():
        run = json.loads(line)
        rows = run["rows"]
        assert len(rows) == run["n"] and len(run["warm"]) == run["c"]
        assert all(r["output"] == 32 and r["finish"] == "length" for r in rows)
        print(
            f.stem,
            run["case"],
            "C",
            run["c"],
            "N",
            run["n"],
            "input",
            sorted({r["prompt"] for r in rows}),
            "cached",
            sum(r["cached"] for r in rows),
        )
        for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
            values = [r[key] for r in rows]
            p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
            print(f"  {key} P50 {statistics.median(values):.2f}  P95 {p95:.2f}")
        print(
            "  output tokens/s",
            round(sum(r["output"] for r in rows) / run["seconds"], 2),
        )
