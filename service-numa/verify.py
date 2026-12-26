"""Verify paired service samples. All latency measurements are in milliseconds."""

import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
WARMUPS = {"default": 6, "bound": 6, "prewarmed": 11}


def summarize(rows, key):
    values = sorted(float(r[key]) for r in rows)
    return median(values), values[ceil(0.95 * len(values)) - 1]


def main():
    arms = defaultdict(list)
    with (ROOT / "http.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assert int(row["index"]) == len(arms[row["arm"]])
            assert int(row["cached_tokens"]) == 0
            assert int(row["first_content_tokens"]) == 1
            assert int(row["last_content_tokens"]) + 1 == int(row["completion_tokens"])
            assert row["finish"] == "stop"
            assert row["answer"] == row["expected"]
            arms[row["arm"]].append(row)

    assert set(arms) == set(WARMUPS)
    print("arm case count TTFT_P50 TTFT_P95 E2E_P50 E2E_P95 max_TTFT")
    measured = {}
    for name, rows in arms.items():
        n = WARMUPS[name]
        assert [r["phase"] for r in rows] == ["warmup"] * n + ["measured"] * 72
        measured[name] = rows[n:]
        for kind, count in (("single", 32), ("triple", 32), ("text", 8)):
            group = [r for r in rows[n:] if r["case"] == kind]
            assert len(group) == count
            stats = summarize(group, "ttft_ms") + summarize(group, "e2e_ms")
            maximum = max(float(r["ttft_ms"]) for r in group)
            print(name, kind, count, *(f"{v:.2f}" for v in (*stats, maximum)))

    for group in zip(*measured.values(), strict=True):
        for key in (
            "case",
            "expected",
            "prompt_tokens",
            "image_tokens",
            "completion_tokens",
        ):
            assert len({r[key] for r in group}) == 1

    print("case faster_pairs median_saving_ms")
    for kind in ("single", "triple", "text"):
        deltas = [
            float(a["ttft_ms"]) - float(b["ttft_ms"])
            for a, b in zip(measured["default"], measured["bound"], strict=True)
            if a["case"] == kind
        ]
        print(kind, sum(v > 0 for v in deltas), f"{median(deltas):.2f}")

    with (ROOT / "control.csv").open(encoding="utf-8") as f:
        control = list(csv.DictReader(f))
    assert len(control) == 18
    for a, b in zip(control, arms["bound"][:18], strict=True):
        for key in (
            "index",
            "case",
            "expected",
            "answer",
            "cached_tokens",
            "prompt_tokens",
        ):
            assert a[key] == b[key]
    check_captures("captures.csv", arms["prewarmed"])
    check_captures("control_captures.csv", control)


def check_captures(path, rows):
    with (ROOT / path).open(encoding="utf-8") as f:
        events = list(csv.DictReader(f))
    assert events
    for event in events:
        request = rows[int(event["index"])]
        start, end = float(event["start_ms"]), float(event["end_ms"])
        assert 0 <= start <= end <= float(request["ttft_ms"])
        assert abs(end - start - float(event["host_duration_ms"])) < 0.00001
        print(path, event["type"], event["index"], f"{end - start:.2f}")


if __name__ == "__main__":
    main()
