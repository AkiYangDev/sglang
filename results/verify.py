import csv
import json
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root / "summary.json").read_text())
for r in data:
    if r["cann"] != "9.2.0":
        continue
    k = r["case"]
    with (root / (k + "-rows.csv")).open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == r["n"] == 12
    seconds = max(float(x["end_s"]) for x in rows)
    tps = r["delta"]["prompt_tokens_total"] / seconds
    ttft = [float(x["ttft_ms"]) for x in rows]
    assert math.isclose(tps, r["input_tps"])
    assert math.isclose(statistics.mean(ttft), r["mean_ttft_ms"])
    assert math.isclose(max(ttft), r["max_ttft_ms"])
    assert r["delta"]["cached_tokens_total"] == 0
    print(k, statistics.mean(ttft), tps)
for name in ("9.2.0", "9.3 beta.1"):
    runs = [r for r in data if r["cann"] == name]
    n = sum(r["n"] for r in runs)
    mean = sum(r["n"] * r["mean_ttft_ms"] for r in runs) / n
    tps = sum(r["delta"]["prompt_tokens_total"] for r in runs) / sum(r["duration_s"] for r in runs)
    print(name, n, mean, tps, tps / 8)
