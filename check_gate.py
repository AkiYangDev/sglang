import json
import statistics as st
from pathlib import Path

rows = [
    json.loads(l)
    for l in Path("gate.log").read_text().splitlines()
    if l.startswith("{")
]
assert len(rows) == 36 and Path("gate.log").read_text().strip().endswith("PASS")
for r in rows:
    a, b = r["us"]
    r["pct"] = 100 * (b / a - 1)
    print(
        r["dtype"][6:],
        r["d"],
        r["n"],
        r["mode"],
        round(a, 3),
        round(b, 3),
        round(r["pct"], 2),
    )
for group in [rows, [r for r in rows if r["n"] >= 256 and "bf" in r["dtype"]]]:
    dt = [r["pct"] for r in group]
    print("cases", len(dt), "min median max", min(dt), st.median(dt), max(dt))
