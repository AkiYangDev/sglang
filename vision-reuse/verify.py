"""Check device comparison flags and show rank-zero medians."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def compare(name, skip):
    values = defaultdict(lambda: [[], []])
    with Path(__file__).with_name(name).open(newline="") as stream:
        for count, row in enumerate(csv.DictReader(stream), 1):
            assert row["match"] == "True", (name, count)
            if int(row["rank"]) or int(row["idx"]) < skip:
                continue
            phase = row.get("phase")
            if phase == "warmup":
                continue
            if phase is None:
                phase = "graph" if int(row["graphs"]) else "eager"
            values[row["key"], phase][int(row["arm"])].append(float(row["ms"]))
    print(name, count, "exact rank checks")
    for (grid, phase), (old, new) in values.items():
        assert len(old) == len(new) == (8 if skip == 4 else 20)
        print(grid, phase, round(median(old), 3), round(median(new), 3))


compare("requests.csv", 16)
compare("capture.csv", 4)
