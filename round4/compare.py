"""Compare matched runs. Retain wall time and validate every response."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

ROOT = Path("/out") if Path("/out").exists() else Path(__file__).parent / "gresults"


def read(path):
    for line in path.read_text().splitlines():
        wave = json.loads(line)
        if wave.get("phase", wave.get("mode")).startswith("burn"):
            continue
        if wave.get("mode", "").endswith("fixed"):
            continue
        yield wave


def compare(labels):
    expected = None
    for label in labels:
        groups = defaultdict(list)
        seconds = defaultdict(float)
        identity = {}
        for wave in read(ROOT / (label + ".jsonl")):
            rows = wave["rows"]
            r = rows[0]
            if "mode" in wave:
                key = wave["mode"]
                assert len(rows) == 84
            else:
                key = f"{r['family']}{r['images']} C{wave['c']}"
                assert len(rows) == wave["c"]
            for i, row in enumerate(rows):
                assert row["ok"] and row["cached"] == 0
                assert row["target"] == row["output"]
                request = key, wave["trial"], i
                assert request not in identity
                identity[request] = tuple(
                    row[k] for k in ("digest", "prompt", "target", "rank", "serial")
                )
            groups[key].extend(rows)
            seconds[key] += wave["seconds"]
        if expected is not None:
            assert identity == expected
        expected = identity
        print(f"{label:12}    N  TTFT50  TTFT95  TPOT50   E2E50   tok/s   >5s")
        for key, rows in sorted(groups.items()):
            ttft = [r["ttft_ms"] for r in rows]
            p95 = quantiles(ttft, n=20, method="inclusive")[-1]
            tpot = median(r["tpot_ms"] for r in rows)
            e2e = median(r["e2e_ms"] for r in rows)
            speed = sum(r["output"] for r in rows) / seconds[key]
            print(
                f"{key:13} {len(rows):3} {median(ttft):7.1f} {p95:7.1f} {tpot:7.2f} "
                f"{e2e:7.1f} {speed:7.2f} {sum(t > 5000 for t in ttft):5}"
            )
    print(
        f"{len(expected)} requests per run. Inputs, lengths and rank hints match. No prefix hits."
    )


if __name__ == "__main__":
    compare(sys.argv[1:])
