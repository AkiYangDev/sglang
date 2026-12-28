"""Summarize SGLang routing trials and aligned, fixed-rank long generations."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

from compare import read

ROOT = Path("/out") if Path("/out").exists() else Path(__file__).parent / "gresults"


def metrics(waves):
    rows = [row for wave in waves for row in wave["rows"]]
    tokens = sum(row["output"] for row in rows)
    seconds = sum(wave["seconds"] for wave in waves)
    assert all(r["ok"] and not r["cached"] and r["target"] == r["output"] for r in rows)

    def stats(key):
        vals = [row[key + "_ms"] for row in rows]
        return median(vals), quantiles(vals, n=20, method="inclusive")[-1]

    return {
        "n": len(rows),
        "tokens": tokens,
        "seconds": seconds,
        "speed": tokens / seconds,
        "ttft": stats("ttft"),
        "tpot": stats("tpot"),
        "e2e": stats("e2e"),
        "slow": sum(row["ttft_ms"] > 5000 for row in rows),
        "bundled": sum(row["events"] != row["output"] for row in rows),
    }


def results(tags):
    output = {}
    identity = None
    for tag in tags:
        samples = list(read(ROOT / (tag + ".jsonl")))
        mapping = {}
        grouped = defaultdict(list)
        for w in samples:
            for i, row in enumerate(w["rows"]):
                key = (
                    w.get("mode", "explicit"),
                    w["trial"],
                    w.get("c", 8),
                    i,
                    row["serial"],
                )
                assert key not in mapping
                mapping[key] = tuple(
                    row[k] for k in ("digest", "prompt", "target", "rank")
                )
            if "mode" in w:
                key = w["mode"]
            else:
                r = w["rows"][0]
                key = f"{r['family']}{r['images']}-c{w['c']}"
            grouped[key].append(w)
        if identity is not None:
            assert identity == mapping
        identity = mapping
        grouped["total"] = samples
        output[tag] = {key: metrics(group) for key, group in grouped.items()}
    return output


if __name__ == "__main__":
    print(
        "tag       group          N    tokens   TTFT50  TTFT95  TPOT50    E2E50    E2E95   tok/s   >5s"
    )
    for tag, groups in results(sys.argv[1:]).items():
        for key, value in groups.items():
            print(
                f"{tag:9} {key:13} {value['n']:3} {value['tokens']:9} {value['ttft'][0]:8.1f} {value['ttft'][1]:7.1f} "
                f"{value['tpot'][0]:7.2f} {value['e2e'][0]:8.1f} {value['e2e'][1]:8.1f} {value['speed']:7.2f} {value['slow']:5}"
            )
