"""Pool the two ordered and two shuffled windows. Exclude the fixed-rank warmup."""

import json
from pathlib import Path
from statistics import median, quantiles

root = Path("/out") if Path("/out").exists() else Path(__file__).parent / "gresults"
print("C8 auto routing, four windows. Latencies in ms, output tokens/s.")
print(
    "run         N    tokens    sec   tok/s  TTFT50  TTFT95  >5s  TPOT50    E2E50    E2E95"
)
for tag in ("mixed", "room-mix"):
    waves = [
        w
        for w in map(json.loads, (root / (tag + ".jsonl")).read_text().splitlines())
        if w["mode"].endswith("-auto")
    ]
    rows = [r for w in waves for r in w["rows"]]
    assert len(waves) == 4 and len(rows) == 336
    assert all(r["ok"] and not r["cached"] and r["rank"] is None for r in rows)
    tokens = sum(r["output"] for r in rows)
    seconds = sum(w["seconds"] for w in waves)
    ttft = [r["ttft_ms"] for r in rows]
    tpot = [r["tpot_ms"] for r in rows]
    e2e = [r["e2e_ms"] for r in rows]
    print(
        f"{tag:10} {len(rows):3} {tokens:9} {seconds:6.2f} {tokens / seconds:7.2f} "
        f"{median(ttft):7.2f} {quantiles(ttft, n=20, method='inclusive')[-1]:7.2f} "
        f"{sum(t > 5000 for t in ttft):4} {median(tpot):7.2f} {median(e2e):8.2f} "
        f"{quantiles(e2e, n=20, method='inclusive')[-1]:8.2f}"
    )
