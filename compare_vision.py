"""Replay the row example and rank-0 task intervals. Standard library only."""

import csv
from pathlib import Path


def check_positions():
    # A has three text rows. B has an eight-row image starting at position 3.
    span = list("S12|34|E")
    for left in range(12):
        for right in range(left + 1, 13):
            original = ["."] * 3 + span + ["."]
            expected = ["."] * 3 + original[left:right]
            direct = ["."] * len(expected)
            masked = direct.copy()
            if left < 11 and right > 3:
                # SGLang: inclusive end 10, then a contiguous destination.
                src = span[max(3, left) - 3 : min(10 + 1, right) - 3]
                start = 3 + max(3 - left, 0)
                direct[start : start + len(src)] = src
                # vLLM: offset 3, length 8, all span positions carry embeddings.
                lo, hi = max(left - 3, 0), min(right - 3, 8)
                base = 3 + 3 - left
                mask = [base + lo <= i < base + hi for i in range(len(expected))]
                values = iter(span[lo:hi])
                for i, flag in enumerate(mask):
                    if flag:
                        masked[i] = next(values)
                assert next(values, None) is None
            assert direct == masked == expected
            if (left, right) == (5, 12):
                print("B[5:12] packed:", "".join(expected))


def report():
    with Path(__file__).with_name("vision-tasks.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("policy   tasks   FIA sum   window   covered   uncovered  (ms)")
    for policy in ("sg-default", "sg", "vl"):
        tasks = sorted(
            (int(r["start_ns"]), int(r["end_ns"]), r["operator"])
            for r in rows if r["policy"] == policy
        )
        fia = [(a, b) for a, b, op in tasks if op == "FusedInferAttentionScore"]
        assert len(fia) == 32 and fia[0][0] == 0
        covered = end = 0
        for a, b, _ in tasks:
            covered += max(0, b - max(a, end))
            end = max(end, b)
        assert end == fia[-1][1]
        values = sum(b - a for a, b in fia), end, covered, end - covered
        print(f"{policy:10} {len(tasks):3}", *(f"{v / 1e6:9.3f}" for v in values))


if __name__ == "__main__":
    check_positions()
    report()
