"""Check the semantic tests separately from the timed windows."""

import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def answers(label):
    for suite in ("smoke", "order", "stress", "chunk"):
        for line in (
            (ROOT / "gresults" / f"{label}-{suite}.jsonl").read_text().splitlines()
        ):
            row = json.loads(line)
            key = row.get("digest", (row.get("name"), row.get("index")))
            result = row.get("text", row.get("answer"))
            assert result and row["finish"] == "stop", row
            yield suite, key, row["expected"], result, row["ok"]


def check(tags):
    control = list(answers(tags[0]))
    for tag in tags:
        rows = list(answers(tag))
        assert len(rows) == len(control) == 117
        assert [r[:3] for r in rows] == [r[:3] for r in control]
        print(
            tag,
            "correct",
            sum(r[-1] for r in rows),
            "of",
            len(rows),
            "identical outputs",
            sum(a[3] == b[3] for a, b in zip(rows, control)),
            "changed verdicts",
            sum(a[-1] != b[-1] for a, b in zip(rows, control)),
        )


def micro():
    for mode in ("base", "packed"):
        results = [
            r
            for path in (ROOT / "micro" / (mode + "-3")).glob("*.json")
            for r in json.loads(path.read_text())
        ]
        assert len(results) == 32 and all(r["exact"] for r in results)
        for n in (1, 2, 622, 1024):
            samples = [us for r in results if r["tokens"] == n for us in r["us"]]
            assert len(samples) == 96
            print(
                mode,
                n,
                "tokens",
                len(samples),
                "samples",
                round(median(samples), 3),
                "us",
            )


if __name__ == "__main__":
    check(sys.argv[1:])
    micro()
