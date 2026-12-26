"""Validate the graph experiments and reproduce rank 0 latency in milliseconds."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def load(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats(rows):
    values = sorted(float(row["ms"]) for row in rows)
    return (
        mean(values),
        median(values),
        values[math.ceil(0.95 * len(values)) - 1],
        max(values),
    )


def main():
    groups = defaultdict(list)
    for row in load("requests.csv"):
        assert row["exact"] == "1"
        key = int(row["tp"]), int(row["rank"]), row["case"], row["policy"]
        groups[key].append(row)

    for tp in (4, 8):
        for case, size in (
            ("rotate", 140),
            ("short", 184),
            ("repeat", 52),
            ("stale", 536),
        ):
            for rank in range(tp):
                control, candidate = [
                    groups[tp, rank, case, arm] for arm in ("previous", "candidate")
                ]
                assert len(control) == len(candidate) == size
                for a, b in zip(control, candidate):
                    assert all(a[k] == b[k] for k in ("image", "index", "round"))
                    changed = case == "stale" and a["index"] == "196"
                    assert (a["captured"] != b["captured"]) == changed
                    if changed:
                        assert b["captured"] == "1"

    print("TP case policy n mean P50 P95 max")
    for (tp, rank, case, arm), rows in sorted(groups.items()):
        if rank:
            continue
        print(tp, case, arm, len(rows), *(f"{v:.2f}" for v in stats(rows)))
        if case == "stale":
            section = [r for r in rows if 164 <= int(r["index"]) < 260]
            assert len(section) == 192
            print(
                tp, "new_grid", arm, len(section), *(f"{v:.2f}" for v in stats(section))
            )

    streams = load("streams.csv")
    assert [r["capture"] for r in streams if r["result"] == "107025"] == ["29"]
    assert len({r["torch_stream_id"] for r in streams if r["variant"] == "shared"}) == 1
    samples = load("recapture.csv")
    assert len({(r["rank"], r["capture"], r["index"]) for r in samples}) == 4 * 48 * 8
    for exchange in ("instrumented", "base", "even", "equal", "split"):
        rows = [
            r
            for r in load("phases.csv")
            if r["exchange"] == exchange
            and r["target"] == "single"
            and r["rank"] == "0"
            and r["index"] == "6"
        ]
        assert len(rows) == 4
        fields = ("total_ms", "enter_ms", "blocks_ms", "exit_ms", "replay_ms")
        print(exchange, *(f"{median(float(r[k]) for r in rows):.2f}" for k in fields))


if __name__ == "__main__":
    main()
