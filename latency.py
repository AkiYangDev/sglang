"""Recompute C1 TTFT medians from the published 1214 SGLang baseline."""

import json
from pathlib import Path
from statistics import median
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/AkiYangDev/sglang/"
    "3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-bench.jsonl"
)
with urlopen(URL, timeout=45) as response:
    groups = [json.loads(line) for line in response if line.strip()]

out = {}
for name, length in [("single", 228), ("large", 1012)]:
    (group,) = [
        g
        for g in groups
        if g["stage"] == "measure" and g["concurrency"] == 1 and g["case"] == name
    ]
    rows = group["rows"]
    assert len(rows) == 20
    assert all(
        not r.get("error")
        and r["cached"] == 0
        and r["prompt"] == length
        and r["output"] == 16
        for r in rows
    )
    ms = [r["ttft"] for r in rows]
    assert ms == [r["content_ms"][0] for r in rows]
    out[name] = dict(
        prompt=length, output=16, requests=20, failures=0, ttft_ms=ms, p50_ms=median(ms)
    )
    print(name, length, median(ms))
Path("ttft.json").write_text(json.dumps(out, indent=2))
