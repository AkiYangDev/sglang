"""Calculate pooled throughput and per-window latency from the published JSONL."""

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

for folder in sys.argv[1:]:
    root = Path(folder)
    log = (root / "allocator.txt").read_text()
    alarm_times = re.findall(r"W(\d{4} \d\d:\d\d:\d\d\.\d+)", log)
    memory = [
        (float(fields[0]), int(fields[-2]) / 2**20)
        for rank in range(4)
        for line in (root / f"peak{rank}.tsv").read_text().splitlines()
        if (fields := line.split())
    ]
    for prefix in ("n", "tri"):
        tokens, seconds = 0, 0
        for path in sorted(root.glob(f"*-{prefix}*.jsonl")):
            data = json.loads(path.read_text())
            rows = data["rows"]
            assert data["c"] == len(rows)
            assert all(
                (r["prompt"], r["output"], r["cached"], r["finish"])
                == (4096, 1024, 0, "length")
                for r in rows
            )
            ttft = [r["ttft_ms"] / 1000 for r in rows]
            begin = min(r["start"] for r in rows)
            end = max(r["end"] for r in rows)
            year = datetime.fromtimestamp(begin, UTC).year
            alarms = sum(
                begin
                <= datetime.strptime(str(year) + raw, "%Y%m%d %H:%M:%S.%f")
                .replace(tzinfo=UTC)
                .timestamp()
                <= end
                for raw in alarm_times
            )
            duration = data["seconds"]
            count = sum(r["output"] for r in rows)
            free = min(m for ts, m in memory if begin <= ts <= end)
            tpot = median(r["tpot_ms"] for r in rows)
            e2e = median(r["e2e_ms"] for r in rows) / 1000
            print(
                f"| [{path.stem}]({path.as_posix()}) | {count / duration:.2f} | {median(ttft):.2f} / {max(ttft):.2f} | {tpot:.2f} | {e2e:.2f} | {duration:.2f} | {free:.0f} | {alarms} |"
            )
            tokens += count
            seconds += duration
        if tokens:
            print(
                f"{root.name} {prefix} {tokens} tokens / {seconds:.3f} s = {tokens / seconds:.2f} token/s"
            )
