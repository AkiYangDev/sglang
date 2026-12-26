"""Recompute the unprofiled latency and check the timeline export."""

import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


def main():
    samples = defaultdict(list)
    for row in rows("samples.csv"):
        samples[row["run"], row["case"]].append(float(row["total_ms"]))
    assert len(samples) == 60
    assert all(len(values) == 20 for values in samples.values())
    outputs = {(r["run"], r["case"]): r for r in rows("outputs.csv")}
    assert outputs.keys() == samples.keys()
    for (run, case), result in outputs.items():
        base = outputs["sg38", case]
        for field in ("image_sha256", "spans", "shape"):
            assert result[field] == base[field]
        if run.startswith("opt"):
            assert result["embedding_sha256"] == base["embedding_sha256"]
        if run != "sg38":
            continue
        print(case)
        for engine in ("opt38", "vl38"):
            values = sorted(samples[engine, case] + samples[engine + "rep", case])
            p95 = values[ceil(0.95 * len(values)) - 1]
            print(f"  {engine}: P50 {median(values):.2f} ms, P95 {p95:.2f} ms")
    markers = set()
    for row in rows("insight-windows.csv"):
        markers.add(row["marker"])
        elapsed_ns = int(row["end_ns"]) - int(row["start_ns"])
        assert round(float(row["wall_ms"]) * 1e6) == elapsed_ns
    expected = {
        f"{run}_{case}_{i}"
        for run in ("sg38", "opt38", "vl38")
        for case in ("single", "pair", "large", "mixed")
        for i in range(3)
    }
    assert markers == expected


if __name__ == "__main__":
    main()
