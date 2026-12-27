"""Compute client metrics from the actual request and window records."""

import collections
import datetime
import json
import os
import statistics
import sys
from pathlib import Path


def records(path):
    with Path(path).open() as src:
        for line in src:
            yield json.loads(line)


def groups(folder, phase):
    by_key = collections.defaultdict(list)
    for run in records(Path(folder) / f"{phase}.jsonl"):
        if run["phase"] == "burn":
            continue
        req = run["rows"][0]
        key = (run["phase"], req["family"], req["images"], req["target"], run["c"])
        by_key[key].append(run)
    return by_key


def summarize(runs):
    rows = [row for run in runs for row in run["rows"]]
    ok = [r for r in rows if r["ok"]]
    duration = sum(run["seconds"] for run in runs)
    result = dict(
        n=len(rows),
        failures=len(rows) - len(ok),
        runs=len(runs),
        seconds=duration,
        output=sum(r["output"] for r in ok),
        cached=sum(r["cached"] for r in ok),
        tokens=sorted({r["prompt"] for r in ok}),
        events=sum(r["events"] != r["output"] for r in ok),
    )
    result["speed"] = result["output"] / duration
    for field in ("ttft", "tpot", "e2e"):
        values = [row[field + "_ms"] for row in ok]
        result[field] = statistics.median(values)
        result[field + "95"] = statistics.quantiles(values, n=100, method="inclusive")[
            94
        ]
    return result


def table(folder, phase, family=None):
    print(
        "mode    data   img  out C  N failed hit  in   TTFT50  TTFT95  TPOT50   E2E50   tok/s"
    )
    for key, runs in sorted(groups(folder, phase).items()):
        name, kind, images, target, c = key
        if family and kind != family:
            continue
        r = summarize(runs)
        prompt = r["tokens"][0] if len(r["tokens"]) == 1 else "var"
        print(
            f"{name:7} {kind:7} {images} {target:4} {c} {r['n']:2} {r['failures']:4} "
            f"{r['cached']:4} {prompt:4} {r['ttft']:7.1f} {r['ttft95']:7.1f} "
            f"{r['tpot']:7.2f} {r['e2e']:8.1f} {r['speed']:7.2f}"
        )
        assert r["runs"] == 3 and r["failures"] == r["cached"] == 0


def steady(folder, tag):
    params = json.loads((folder / "steady.json").read_text())
    rows = list(records(folder / "steady.jsonl"))
    r = summarize([{**params, "rows": rows}])
    cutoff = params["start"] + params["duration"]
    samples = [
        s["hbm_mib"]
        for s in records(folder / (tag + ".samples"))
        if params["start"]
        <= datetime.datetime.fromisoformat(s["utc"]).timestamp()
        <= cutoff
    ]
    print("SGLang DS1214   |   4 x 950DT   |   Engram packed host rows")
    print(
        "closed loop",
        params["concurrency"],
        "clients   admission (s)",
        params["duration"],
    )
    print("wall time incl. drain (s)", round(r["seconds"], 2))
    print(f"requests {r['n']}   failed {r['failures']}   cached {r['cached']}")
    print(f"output {r['output']} tokens     throughput {r['speed']:.2f} tokens/s")
    print("latency (ms)       P50      P95")
    for k in ("ttft", "tpot", "e2e"):
        print(f"{k.upper():16}{r[k]:7.2f}  {r[k + '95']:8.2f}")
    print("HBM samples", len(samples), "     NPU0   NPU1   NPU2   NPU3")
    print("HBM max (MiB)       ", *(max(x) for x in zip(*samples)))
    print("HBM last (MiB)      ", *samples[-1])
    print("output lengths", dict(collections.Counter(x["target"] for x in rows)))
    print("image groups", dict(collections.Counter(x["family"] for x in rows)))
    assert r["output"] == params["output"] and r["n"] == params["ok"]
    assert not r["cached"] and not r["failures"]


if __name__ == "__main__":
    folder = Path("/out")
    mode = sys.argv[1]
    if mode == "steady":
        steady(folder, os.environ["TAG"])
    elif mode in ("matrix", "route"):
        table(folder, *sys.argv[1:])
    elif mode in ("memory", "pad", "function", "fast"):
        lines = (folder / "quick.log").read_text().splitlines()
        begin, end = {
            "memory": ("TP   EP", "GET /v1/models"),
            "pad": ("NPU DS1214", "QUICK_OK"),
            "function": ("+ python3 -I check.py order", "order1211"),
            "fast": ("+ python3 -I measure.py 1", "three   8"),
        }[mode]
        first = next(i for i, l in enumerate(lines) if l.startswith(begin))
        last = next(i for i, l in enumerate(lines) if l.startswith(end))
        print("\n".join(lines[first : last + 1]))
