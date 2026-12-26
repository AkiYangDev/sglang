import json
import math
import statistics as st
from pathlib import Path


def med(x):
    return st.median(x)


def pct(x):
    return sorted(x)[math.ceil(0.95 * len(x)) - 1]


d = {}
for line in Path("validate.tsv").read_text().splitlines():
    key, arm, n, ns = line.split()
    assert key not in d
    d[key] = (arm, int(n), int(ns) * 1e-6)
rows = {}
for file in ["client.log", "second.log"]:
    lines = Path(file).read_text().splitlines()
    assert lines[-1] == "PASS" and len(lines) == 169
    for line in lines[:-1]:
        v = json.loads(line)
        tag, n, i, arm = v["id"].split("_")
        a, b, t = d.pop(v["id"])
        assert (a, b) == (arm, int(n)) == (v["arm"], v["n"])
        if int(i) < 0:
            continue
        assert v["cached"] == int(n) - 256
        v["schema"] = t
        rows[tag, int(n), int(i), arm] = v
assert not d and len(rows) == 288
out = []
for tags in ["a", "b", "ab"]:
    for n in (4096, 32768, 131072):
        pairs = [
            (rows[tag, n, i, "main"], rows[tag, n, i, "head"])
            for tag in tags
            for i in range(24)
        ]
        assert all(
            a["tokens"] == b["tokens"] and len(a["tokens"]) == 1 for a, b in pairs
        )
        r = {"trial": tags, "n": n, "pairs": len(pairs)}
        for name in ("schema", "ttft", "e2e"):
            x, y = zip(*[(a[name], b[name]) for a, b in pairs])
            r[name] = [
                round(z, 3)
                for z in (
                    med(x),
                    med(y),
                    med([a - b for a, b in zip(x, y)]),
                    pct(x),
                    pct(y),
                    sum(a > b for a, b in zip(x, y)),
                )
            ]
        print(r)
        out.append(r)
Path("summary.json").write_text(json.dumps(out, indent=2))
