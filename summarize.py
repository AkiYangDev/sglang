import collections
import json
import sqlite3
import statistics as st
from pathlib import Path

folder = Path(__file__).resolve().parent


def load(tag):
    return json.loads((folder / (tag + ".json")).read_text())


tags = ["sg97", "vlnew", "native97"]
summary = {}
for name, case in load("sg97").items():
    summary[name] = {}
    for tag in tags:
        runs = [load(tag)[name], load(tag + "rep")[name]]
        for one in runs:
            assert (
                one["hashes"] == case["hashes"]
                and one["lens"] == case["lens"]
                and one["shape"] == case["shape"]
            )
            assert one["sha"] == runs[0]["sha"]
        xs = [a for r in runs for a in r["raw"]]
        assert len(xs) == 40
        host, sync, e2e = zip(*xs)
        summary[name][tag] = dict(
            p50=st.median(e2e),
            p95=sorted(e2e)[37],
            host=st.mean(host),
            sync=st.mean(sync),
            avg=st.mean(e2e),
            runs=[r["p50"][2] for r in runs],
            diff=runs[0].get("diff"),
        )
    print(name, *[round(v["p50"], 3) for v in summary[name].values()])
(folder / "summary.json").write_text(json.dumps(summary, indent=2))
for tag in tags[:2]:
    conn = sqlite3.connect(folder / tag / "ascend_pytorch_profiler.db")
    spans = conn.execute(
        "select s.value,cast(startNs as integer),cast(endNs as integer) from PYTORCH_API p join STRING_IDS s on s.id=p.name where s.value like ? order by startNs",
        (tag + "_%",),
    ).fetchall()
    tasks = conn.execute(
        "select startNs,endNs,s.value from TASK t join COMPUTE_TASK_INFO c using(globalTaskId) join STRING_IDS s on c.name=s.id order by startNs"
    ).fetchall()
    assert len(spans) == 15
    markers = {}
    for label, start, end in spans:
        ops = collections.defaultdict(list)
        last = start
        coverage = 0
        for a, b, op in tasks:
            a, b = max(start, a), min(end, b)
            if b <= a:
                continue
            coverage += max(b - max(a, last), 0)
            last = max(last, b)
            ops[op].append((b - a) / 1e6)
        markers[label] = dict(
            wall=(end - start) / 1e6,
            busy=coverage / 1e6,
            count=sum(map(len, ops.values())),
            ops={
                op: [len(vals), sum(vals)]
                for op, vals in sorted(ops.items(), key=lambda i: -sum(i[1]))
            },
        )
    (folder / (tag + "-profile.json")).write_text(json.dumps(markers, indent=2))
