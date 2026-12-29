import json
import re
import statistics as st
import sys
from pathlib import Path

p = Path(sys.argv[1])
d = json.loads(p.with_suffix(".jsonl").read_text())
r = d["rows"]
s = p.with_suffix(".events").read_text()
decode = [int(x) for x in re.findall(r"Decode batch, #running-req: (\d+)", s)]
queue = [int(x) for x in re.findall(r"#queue-req: (\d+)", s)]
assert len(r) == d["c"] and all(
    a.get("prompt") == 4096
    and a.get("output") == 1024
    and a.get("cached") == 0
    and a.get("finish") == "length"
    for a in r
), r[:1]
tt = [a["ttft_ms"] / 1000 for a in r]
tp = [a["tpot_ms"] for a in r]
e = [a["e2e_ms"] / 1000 for a in r]
overlap = min(a["end"] for a in r) - max(a["start"] + a["ttft_ms"] / 1000 for a in r)
peak = max(decode, default=0)
print(
    p.name,
    "C",
    len(r),
    "peak",
    peak,
    "samples",
    decode.count(peak),
    len(decode),
    "queue",
    max(queue, default=0),
    "overlap",
    round(overlap, 2),
    "ttft50/max",
    round(st.median(tt), 3),
    round(max(tt), 3),
    "tpot",
    round(st.median(tp), 2),
    "e2e",
    round(st.median(e), 2),
    "wall",
    round(d["seconds"], 2),
    "tps",
    round(1024 * len(r) / d["seconds"], 2),
    "retract",
    s.lower().count("retract"),
    flush=True,
)
