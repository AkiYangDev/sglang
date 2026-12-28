"""Summarize scheduler log samples within fully enclosed seconds of each timed window."""

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("gresults")
for label in sys.argv[1:]:
    tag = {"mixed": "host", "room-mix": "room", "balanced": "room"}.get(label, label)
    log = (ROOT / (tag + ".log")).read_text(errors="replace")
    cfg = re.search(
        r"max_total_num_tokens=\d+, chunked_prefill_size=\d+, max_prefill_tokens=\d+, max_running_requests=\d+",
        log,
    )
    print(label, cfg[0])
    intervals = []
    for line in (ROOT / (label + ".jsonl")).read_text().splitlines():
        wave = json.loads(line)
        if not wave.get("mode", wave.get("phase")).startswith("burn"):
            rows = wave["rows"]
            intervals.append(
                (min(r["start"] for r in rows), max(r["end"] for r in rows))
            )
    counts = Counter()
    for stamp, rank, running, graph, queued in re.findall(
        r"^\[([\d-]+ [\d:]+) DP(\d+) [^\n]+?\] Decode batch, #running-req: (\d+), .*?npu graph: (\w+), .*?#queue-req: (\d+)",
        log,
        re.M,
    ):
        sec = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
        if any(t0 <= sec and sec + 1 <= t1 for t0, t1 in intervals):
            counts[int(running), int(queued), graph] += 1
    print("Decode log samples (running, queued, graph):", sum(counts.values()))
    for key, value in sorted(counts.items()):
        print(*key, value)
    print("With queue", sum(n for (_, queued, _), n in counts.items() if queued))
    print("Graph off", sum(n for (_, _, graph), n in counts.items() if graph != "True"))
