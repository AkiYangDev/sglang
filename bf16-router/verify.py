"""Verify per-request output hashes against native routing and recompute throughput."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(name):
    with Path(name + ".csv").open(newline="") as file:
        return list(csv.DictReader(file))


data = defaultdict(dict)
for row in read("matches"):
    group = data[row["mode"], row["case"]]
    key = row["batch_sha256"], row["index"]
    assert key not in group
    group[key] = row
for row in read("summary"):
    mode, case = row["mode"], row["case"]
    base, result = data["native", case], data[mode, case]
    assert result.keys() == base.keys() and len(result) == 192
    assert len({k[0] for k in result}) == 12
    assert all(result[k]["dp"] == base[k]["dp"] for k in result)
    full = sum(result[k]["output_sha256"] == base[k]["output_sha256"] for k in result)
    assert full == int(row["full_matches"])
    assert full == sum(v["matched_prefix"] == v["tokens"] for v in result.values())
    first = sum(int(v["matched_prefix"]) > 0 for v in result.values())
    assert first == int(row["first_matches"])
    e2e = mean(float(r["e2e_ms"]) for r in result.values())
    assert abs(e2e - float(row["mean_e2e_ms"])) < 0.002
    records = Path(mode + ".log").read_text().splitlines()
    assert records[-1] == "DONE"
    timings = [line.split() for line in records if line.startswith(case.replace("-", "/") + " ")]
    assert len(timings) == len({r[1] for r in timings}) == 14
    prompt, output = map(int, case.split("-"))
    tokens = prompt if output == 1 else output
    tps = len(result) * tokens / sum(float(r[2]) for r in timings[2:])
    assert abs(tps - float(row["tps"])) < 0.01
    print(mode, case, "first", first, "full", full, "E2E ms", round(e2e, 2), "tok/s", round(tps, 2))

for mode in ("fixed", "default"):
    path = Path(mode + "-boundary.csv")
    if path.exists():
        rows = read(mode + "-boundary")
        assert len(rows) == 48
        print(mode, "selection boundary", sum(x["standard"] == x["mega"] for x in rows), "/", len(rows))
