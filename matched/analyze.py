"""Compare prefill result scheduling using matched request groups."""

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
POLICIES = ("sg-default", "sg", "vl")


def load(policy, mode):
    path = ROOT / f"{policy}-{mode}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def latency(samples):
    return {
        "p50": median(samples),
        "p95": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def summarize(groups):
    rows = [r for g in groups for r in g["rows"]]
    assert all(g["count"] == len(g["rows"]) for g in groups)
    assert len({g["sha256"] for g in groups}) == 1
    assert all(
        not r.get("error") and r["output"] == 16 and r["cached"] in (0, None)
        for r in rows
    )
    assert len({r["prompt"] for r in rows}) == 1
    window = sum(g["seconds"] for g in groups)
    seconds = [r["content_ms"][1] for r in rows if len(r["content_ms"]) >= 2]
    metrics = {k: latency([r[k] for r in rows]) for k in ("ttft", "tpot", "e2e")}
    return dict(
        requests=len(rows),
        failed=0,
        cached_missing=sum(r["cached"] is None for r in rows),
        prompt=rows[0]["prompt"],
        **metrics,
        second_content_ms=latency(seconds),
        output_tok_s=sum(r["output"] for r in rows) / window,
        ttft_rounds_ms=[median(r["ttft"] for r in g["rows"]) for g in groups],
    )


def summarize_policy(policy):
    groups = {}
    for mode in ("bench", "repeat", "png"):
        for g in load(policy, mode):
            if g["stage"] == "measure":
                key = f"{g['case']}-c{g['concurrency']}"
                groups.setdefault(key, []).append(g)
    return {key: summarize(parts) for key, parts in groups.items()}


def main():
    for mode in ("warmup", "check", "bench", "repeat", "png", "profile"):
        for groups in zip(*(load(p, mode) for p in POLICIES), strict=True):
            fields = ("sha256", "case", "count", "concurrency", "stage")
            assert len({tuple(g[k] for k in fields) for g in groups}) == 1
            lengths = set()
            for g in groups:
                assert len(g["rows"]) == g["count"]
                assert all(not r.get("error") for r in g["rows"])
                lengths.add(tuple(sorted(r["prompt"] for r in g["rows"])))
            assert len(lengths) == 1
    results = {p: summarize_policy(p) for p in POLICIES}
    for p in POLICIES:
        assert sum(x["requests"] for x in results[p].values()) == 400
    for key in results["sg-default"]:
        print(key, *(f"{results[p][key]['ttft']['p50']:.2f}" for p in POLICIES))
    (ROOT / "summary.json").write_bytes(json.dumps(results, indent=2).encode())


if __name__ == "__main__":
    main()
