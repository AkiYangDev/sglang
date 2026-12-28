"""Compare functional outputs independently of timed requests."""

import json
import sys
from pathlib import Path

root = Path("/out") if Path("/out").exists() else Path(__file__).parent / "gresults"


def read(name):
    return [json.loads(r) for r in (root / (name + ".jsonl")).read_text().splitlines()]


def key(r):
    return r.get("digest", (r.get("index"), r.get("name"))), r["expected"]


def answer(r):
    assert r["finish"] == "stop"
    return r.get("text", r.get("answer"))


def audit(labels):
    for suite in ("smoke", "order", "stress", "chunk"):
        ref = read(labels[0] + "-" + suite)
        for tag in labels:
            rows = read(tag + "-" + suite)
            assert list(map(key, ref)) == list(map(key, rows))
            correct = sum(r["ok"] for r in rows)
            print(
                tag,
                suite,
                "correct",
                correct,
                "/",
                len(rows),
                "same text",
                sum(answer(a) == answer(b) for a, b in zip(rows, ref)),
                "same verdict",
                sum(a["ok"] == b["ok"] for a, b in zip(rows, ref)),
            )
            if suite == "order":
                print(
                    "   ",
                    [
                        (t, sum(r["ok"] for r in rows if r["tag"] == t))
                        for t in ("574", "573", "photo")
                    ],
                )


if __name__ == "__main__":
    audit(sys.argv[1:])
