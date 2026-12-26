"""Summarize unprofiled, closed-loop, OpenAI streaming requests."""

import json
import math
import statistics
import sys
from pathlib import Path


def summarize(file):
    output = {}
    for line in file.read_text().splitlines():
        g = json.loads(line)
        if g["stage"] != "measure":
            continue
        key = f"{g['case']}-c{g['concurrency']}"
        assert len(g["rows"]) == g["count"]
        ok = [r for r in g["rows"] if not r.get("error")]
        if not ok:
            raise ValueError(key)
        metrics = {}
        for field in ["ttft", "tpot", "e2e"]:
            values = sorted(r[field] for r in ok)
            metrics[field] = dict(
                p50=statistics.median(values),
                p95=values[math.ceil(0.95 * len(values)) - 1],
            )
        output[key] = dict(
            body_sha256=g["sha256"],
            requests=g["count"],
            failed=g["count"] - len(ok),
            input_lengths=sorted(set(r["prompt"] for r in ok)),
            output_lengths=sorted(set(r["output"] for r in ok)),
            reported_cached=sorted(
                set(r["cached"] for r in ok if r["cached"] is not None)
            ),
            output_tok_s=sum(r["output"] for r in ok) / g["seconds"],
            requests_s=len(ok) / g["seconds"],
            **metrics,
        )
    return output


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    sg, vl = [summarize(root / f"{tag}-bench.jsonl") for tag in ("sg", "vl")]
    assert sg.keys() == vl.keys() and len(sg) == 8
    for key, a in sg.items():
        v = vl[key]
        assert a["body_sha256"] == v["body_sha256"] and a["requests"] == v["requests"]
        print(
            key,
            *(
                f"{x['input_lengths']} {x['output_lengths']} {x['ttft']['p50']:.2f} {x['tpot']['p50']:.2f} {x['e2e']['p50']:.2f} {x['output_tok_s']:.2f} {x['failed']}"
                for x in [a, v]
            ),
        )
    (root / "summary.json").write_text(json.dumps(dict(sg=sg, vl=vl), indent=2))
