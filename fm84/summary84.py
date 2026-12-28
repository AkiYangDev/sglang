from pathlib import Path
import json, statistics as st, sys

root = Path(sys.argv[1])


def rows(name):
    return [
        json.loads(x) for x in (root / name).read_text(encoding="utf8").splitlines()
    ]


for f in ["bench1.jsonl", "bench2.jsonl"]:
    for x in rows(f):
        data = x["rows"]
        n = x["n"]
        assert len(data) == n and all(
            r["finish"] == "length" and r["output"] == 32 for r in data
        )
        assert len(set(r["prompt"] for r in data)) == 1
        print(
            x["case"],
            x["c"],
            n,
            data[0]["prompt"],
            sum(r["cached"] for r in data),
            *[
                round(
                    st.quantiles(
                        [r[k + "_ms"] for r in data], n=100, method="inclusive"
                    )[q - 1],
                    2,
                )
                for k, q in [
                    ("ttft", 50),
                    ("ttft", 95),
                    ("tpot", 50),
                    ("e2e", 50),
                    ("e2e", 95),
                ]
            ],
            round(32 * n / x["seconds"], 2),
            round(x["seconds"], 3),
        )
for key in ["smoke", "order", "stress", "chunk"]:
    data = rows(key + ".jsonl")
    for tag in sorted(set(r.get("name", r.get("tag")) for r in data)):
        part = [r for r in data if r.get("name", r.get("tag")) == tag]
        print(
            key,
            tag,
            len(part),
            sum(bool(r.get("finish")) for r in part),
            sum(r["ok"] for r in part),
            sorted(set(r["usage"]["prompt_tokens"] for r in part)),
            sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in part),
        )
