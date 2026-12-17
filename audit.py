import json
import sys
from collections import Counter
from pathlib import Path

p = Path(sys.argv[1])
with (p / "result.jsonl").open() as f:
    result = json.load(f)
n = int(sys.argv[2])
row = {
    key: result[key]
    for key in (
        "duration",
        "completed",
        "total_input_tokens",
        "total_output_tokens",
        "max_concurrency",
        "mean_ttft_ms",
        "mean_tpot_ms",
        "mean_e2e_latency_ms",
        "output_throughput",
        "p99_tpot_ms",
        "max_concurrent_requests",
        "accept_length",
    )
}
row["per_card"] = result["total_output_tokens"] / result["duration"] / 8
row["failures"] = n - row["completed"]
row["lengths"] = {
    k: dict(Counter(result[k])) for k in ("input_lens", "output_lens", "cached_tokens")
}
row["checks"] = {
    "lengths": row["lengths"]["input_lens"] == {131072: n}
    and row["lengths"]["output_lens"] == {1024: n},
    "cache": row["lengths"]["cached_tokens"] == {130944: n},
    "complete": row["completed"] == n
    and len(result["errors"]) == n
    and not any(result["errors"])
    and row["total_output_tokens"] == n * 1024,
    "stream": len(result["ttfts"]) == n
    and all(t > 0 for t in result["ttfts"])
    and all(result["itls"]),
    "concurrency": row["max_concurrency"] == 512,
}
row["full_run_slo"] = row["mean_tpot_ms"] < 20
print(json.dumps(row, indent=2))
(p / "summary.json").write_text(json.dumps(row, indent=2))
if not all(ok for key, ok in row["checks"].items() if key != "cache" or n == 2048):
    sys.exit(3)
