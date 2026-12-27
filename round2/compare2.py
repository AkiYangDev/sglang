"""Recompute all non-overlapping windows and audit pairwise input equality."""

from pathlib import Path
import csv
import hashlib
import json
import statistics as stats

from report2 import records, groups, summarize

ROOT = Path(__file__).resolve().parent
SG, V = ROOT / "gresults", ROOT / "vgresults"


def signature(row):
    return (
        row["family"],
        row["images"],
        row["serial"],
        row["rank"],
        row["digest"],
        row["prompt"],
        row["target"],
        row["output"],
    )


def audit(directory, phase):
    warm = formal = 0
    sig = []
    last = 0
    for run in records(directory / (phase + ".jsonl")):
        rows = run["rows"]
        assert all(
            r["ok"]
            and r["cached"] == 0
            and r["target"] == r["output"]
            and r["finish"] == "length"
            for r in rows
        )
        assert run["start"] >= last - 0.001
        last = run["start"] + run["seconds"]
        if run["phase"] == "burn":
            assert len(rows) == run["c"]
            warm += len(rows)
        else:
            formal += len(rows)
        sig.append((run["trial"], run["phase"], run["c"], tuple(map(signature, rows))))
    print(directory.name, phase, "warm", warm, "formal", formal, "windows", len(sig))
    return sig


def row_summary(runs):
    result = summarize(runs)
    assert result["runs"] == 3 and result["failures"] == result["cached"] == 0
    assert len(result["tokens"]) == 1
    result["tokens"] = result["tokens"][0]
    result["events_ne_tokens"] = result.pop("events")
    result["client_post_first"] = stats.median(
        (r["e2e_ms"] - r["ttft_ms"]) / (r["output"] - 1)
        for run in runs
        for r in run["rows"]
    )
    speeds = [sum(r["output"] for r in run["rows"]) / run["seconds"] for run in runs]
    result.update(low=min(speeds), high=max(speeds))
    return result


def make_report(phase, dirs):
    signatures = [audit(d, phase) for d in dirs]
    assert all(v == signatures[0] for v in signatures)
    all_groups = [groups(d, phase) for d in dirs]
    assert len(all_groups[0]) == {"route": 8, "matrix": 72, "balanced": 6}[phase]
    rows = []
    for key in sorted(all_groups[0]):
        out = dict(zip(("mode", "kind", "images", "out", "c"), key))
        for prefix, data in zip(("sg", "vllm"), all_groups):
            result = row_summary(data[key])
            out.update(
                {
                    prefix + "_" + k: round(v, 5) if isinstance(v, float) else v
                    for k, v in result.items()
                }
            )
        if len(dirs) > 1:
            out["sg_speed_change_pct"] = round(
                100 * (out["sg_speed"] / out["vllm_speed"] - 1), 2
            )
            out["sg_ttft_reduction_pct"] = round(
                100 * (1 - out["sg_ttft"] / out["vllm_ttft"]), 2
            )
        rows.append(out)
    with (ROOT / (phase + ".csv")).open("w", newline="") as dst:
        writer = csv.DictWriter(dst, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def hot(directory):
    sets = {}
    for n in (4, 5, 6):
        for run in records(directory / f"bench{n}.jsonl"):
            rows = run["rows"]
            assert all(
                r["finish"] == "length" and r["output"] == 32 and r["cached"] == 0
                for r in rows
            )
            sets.setdefault(run["case"], []).append(run)
    for name, runs in sets.items():
        x = [r for run in runs for r in run["rows"]]
        ts = [r["ttft_ms"] for r in x]
        print(
            name,
            len(x),
            "TTFT P50/P95",
            round(stats.median(ts), 1),
            round(stats.quantiles(ts, n=100, method="inclusive")[94], 1),
            "TPOT",
            round(stats.median(r["tpot_ms"] for r in x), 2),
            "E2E",
            round(stats.median(r["e2e_ms"] for r in x), 1),
            "throughput",
            round(sum(r["output"] for r in x) / sum(r["seconds"] for r in runs), 2),
        )


if __name__ == "__main__":
    dirs = [SG, V] if (V / "matrix.jsonl").exists() else [SG]
    for phase in ("route", "matrix", "balanced"):
        if phase == "balanced":
            if not all((d / "balanced.jsonl").exists() for d in dirs):
                continue
            for d in dirs:
                orig = {
                    r["serial"]: r
                    for run in records(d / "matrix.jsonl")
                    for r in run["rows"]
                }
                for run in records(d / "balanced.jsonl"):
                    if run["phase"] == "burn":
                        continue
                    for i, r in enumerate(run["rows"]):
                        assert r["rank"] == i % 4
                        assert signature(dict(r, rank=None)) == signature(
                            orig[r["serial"]]
                        )
        result = make_report(phase, dirs)
        print(phase, len(result), "unique configurations")
    for d in dirs:
        if (d / "bench6.jsonl").exists():
            print("hot", d.name)
            hot(d)
