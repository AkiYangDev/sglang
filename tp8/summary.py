import json
import statistics as st
from pathlib import Path

d = Path(__file__).parent


def load(tag, rank):
    return json.loads((d / "results" / f"{tag}-{rank}.json").read_text())


summary = {}
for tag in ("sg8", "vl8"):
    ranks = [[load(t, r) for r in range(8)] for t in [tag, tag + "rep"]]
    for case in ranks[0][0]:
        outputs = [rank[case] for run in ranks for rank in run]
        assert len({x["sha"] for x in outputs}) == 1
        assert all(
            x["ref"] == x["sha"] and x["diff"] == 0 and len(x["raw"]) == 20
            for x in outputs
        )
        rows = [x for run in ranks for x in run[0][case]["raw"]]
        host, after, total = zip(*rows)
        r = summary.setdefault(case, {})
        if r:
            assert r["sg8"]["lens"] == outputs[0]["lens"]
        r[tag] = dict(
            lens=outputs[0]["lens"],
            p50=st.median(total),
            p95=sorted(total)[37],
            avg=st.mean(total),
            host=st.mean(host),
            after=st.mean(after),
            rank_p50=[
                st.median(x[2] for run in ranks for x in run[i][case]["raw"])
                for i in range(8)
            ],
            rounds=[st.median(x[2] for x in run[0][case]["raw"]) for run in ranks],
        )
for k, r in summary.items():
    a, v = r.values()
    print(
        k,
        " ".join(
            f"{s:.2f}"
            for s in (
                a["p50"],
                v["p50"],
                (1 - a["p50"] / v["p50"]) * 100,
                a["after"],
                v["after"],
                *a["rounds"],
                max(a["rank_p50"]),
            )
        ),
    )
(d / "summary.json").write_text(json.dumps(summary, indent=2))
