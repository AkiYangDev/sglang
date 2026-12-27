"""Additional checks for the four-card run. Invoke from the evidence checkout."""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from report2 import records, summarize

ROOT = Path(__file__).resolve().parent
SG = ROOT / "gresults"
V = ROOT / "vgresults"


def offload():
    for layout, width in (("base", 256), ("packed", 288)):
        for node in (3, 2):
            folder = ROOT / "micro" / f"{layout}-{node}"
            times = defaultdict(list)
            for rank in range(4):
                rows = json.loads((folder / f"{layout}-{rank}.json").read_text())
                assert len(rows) == 8
                assert {(r["layer"], r["tokens"]) for r in rows} == {
                    (l, n) for l in (1, 14) for n in (1, 2, 622, 1024)
                }
                for r in rows:
                    assert r["rank"] == rank and r["exact"] and r["entry"] == width
                    assert r["graph"] == (r["tokens"] <= 2) and len(r["us"]) == 12
                    times[r["tokens"]].extend(r["us"])
            print(
                layout,
                node,
                "us P50",
                {k: round(st.median(v), 2) for k, v in sorted(times.items())},
            )


def steady():
    params = json.loads((SG / "steady.json").read_text())
    start = params["start"]
    rows = list(records(SG / "steady.jsonl"))
    assert len(rows) == params["ok"] and all(
        r["start"] < start + 3600 and r["ok"] and not r["cached"] for r in rows
    )
    assert sum(r["output"] for r in rows) == params["output"]
    slow = [r for r in rows if r["ttft_ms"] > 5000]
    print("TTFT >5s", len(slow), "128 output", sum(r["target"] == 128 for r in slow))
    for slot in range(7):
        x = [r for r in rows if (r["serial"] - 5000) % 7 == slot]
        print(
            "position",
            slot,
            "out",
            x[0]["target"],
            "n",
            len(x),
            "over 5s",
            sum(r["ttft_ms"] > 5000 for r in x),
        )
    for i in range(4):
        x = [r["ttft_ms"] for r in rows if int((r["start"] - start) // 900) == i]
        print(
            "quarter",
            i,
            "n",
            len(x),
            "TTFT95",
            round(st.quantiles(x, n=20, method="inclusive")[-1], 2),
        )
    counters = [
        r
        for r in records(SG / "ddr.jsonl")
        if start <= r["time"] <= start + params["seconds"]
    ]
    for cpu in (192, 288):
        key = f"{cpu}_flux_rd"
        delta = counters[-1][key] - counters[0][key]
        print(
            cpu,
            "read GB/s, estimated at 32 B/count",
            round(32 * delta / (counters[-1]["time"] - counters[0]["time"]) / 1e9, 4),
        )


def mixed():
    groups = defaultdict(list)
    targets = {}
    for run in records(SG / "mixed.jsonl"):
        mode = run["mode"]
        trial = run["trial"]
        if not trial:
            assert len(run["rows"]) == 48
            continue
        rows = run["rows"]
        assert len(rows) == 84 and all(r["ok"] and not r["cached"] for r in rows)
        assert all(
            r["rank"] == (r["client"] % 4 if mode.endswith("fixed") else None)
            for r in rows
        )
        sig = sorted((r["serial"], r["digest"], r["prompt"], r["output"]) for r in rows)
        assert targets.setdefault(trial, sig) == sig
        groups[mode].append(run)
    assert len(groups) == 4
    for name, runs in groups.items():
        assert sorted(r["trial"] for r in runs) == [1, 2]
        r = summarize(runs)
        print(
            name,
            r["n"],
            "TTFT P50/P95, TPOT, E2E, tok/s",
            *(round(r[k], 2) for k in ("ttft", "ttft95", "tpot", "e2e", "speed")),
            "over 5s",
            sum(row["ttft_ms"] > 5000 for run in runs for row in run["rows"]),
        )


def controls():
    pairs = []
    for folder in (SG, V):
        rows = [
            r
            for name in ("smoke", "order", "stress", "chunk")
            for r in records(folder / (name + ".jsonl"))
        ]
        assert len(rows) == 117 and all(r["finish"] == "stop" for r in rows)
        print(folder.name, "fixed set", sum(r["ok"] for r in rows), "/", len(rows))
        x = list(records(folder / "pad.jsonl"))
        assert len(x) == 135
        pairs.append(x)
    assert all(
        (a["case"], a["expected"], a["digest"], a["tokens"])
        == (b["case"], b["expected"], b["digest"], b["tokens"])
        for a, b in zip(*pairs)
    )
    for case in ("573", "574", "right", "full", "left"):
        a, b = ([r for r in rows if r["case"] == case] for rows in pairs)
        print(
            case,
            *(sum(r["expected"] == r["output"] for r in group) for group in (a, b)),
            "identical",
            sum(x["output"] == y["output"] for x, y in zip(a, b)),
        )


if __name__ == "__main__":
    offload()
    steady()
    if (V / "pad.jsonl").exists():
        controls()
    if (SG / "mixed.jsonl").exists():
        mixed()
