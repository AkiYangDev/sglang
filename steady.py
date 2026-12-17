"""Calculate request latency for the native steady-state completion window."""

import json
import math
import statistics as st
import sys
from pathlib import Path

p = Path(sys.argv[1])


def read(f):
    return json.loads((p / f).read_text())


data = read("timing.json")
s = read("steady.jsonl")
r = read("summary.json")
window_start, window_end = s["window_start"], s["window_end"]
assert len(data) == r["completed"] and all(
    ok and n == 1024 and 0 < t < a for b, a, t, n, ok in data
)


def metrics(rows):
    if not rows:
        return {"n": 0, "mean_tpot_ms": None}
    tpots = [1000 * (a - t) / (n - 1) for b, a, t, n, ok in rows]
    return {
        "n": len(rows),
        "mean_tpot_ms": st.mean(tpots),
        "p95_ms": sorted(tpots)[math.ceil(0.95 * len(rows)) - 1],
        "ge20": sum(t >= 20 for t in tpots),
        "mean_ttft_ms": 1000 * st.mean(r[2] for r in rows),
        "mean_e2e_ms": 1000 * st.mean(r[1] for r in rows),
    }


completed = [x for x in data if window_start <= x[0] + x[1] <= window_end]
assert len(completed) == s["completed"]
out = {
    "all": metrics(data),
    "completed": metrics(completed),
    "contained": metrics([x for x in completed if x[0] >= window_start]),
    "decode_contained": metrics([x for x in completed if x[0] + x[2] >= window_start]),
    "by512": [metrics(data[i : i + 512]) for i in range(0, len(data), 512)],
}
assert abs(out["all"]["mean_tpot_ms"] - r["mean_tpot_ms"]) < 1e-7


def counts(file):
    result = {}
    for line in (p / file).read_text().splitlines():
        if not line.startswith("sglang:"):
            continue
        k = line.split("{")[0].split()[0][7:]
        if k in (
            "prompt_tokens_total",
            "generation_tokens_total",
            "cached_tokens_total",
            "spec_verify_calls_total",
            "spec_accepted_tokens_total",
            "spec_draft_tokens_total",
        ):
            result[k] = result.get(k, 0) + int(float(line.split()[-1]))
    return result


a, b = counts("before"), counts("after")
out["delta"] = {k: v - a.get(k, 0) for k, v in b.items()}
(p / "checked.json").write_text(json.dumps(out, indent=2))
print("Extra TPOT by native completion window:", out["completed"], flush=True)
for name, n in [("prompt", 131072), ("generation", 1024), ("cached", 130944)]:
    assert out["delta"][name + "_tokens_total"] == len(data) * n, (name, out["delta"])
