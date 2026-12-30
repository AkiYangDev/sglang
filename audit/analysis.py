from pathlib import Path
import sqlite3, json, statistics, collections


def db(n, r):
    path = next(Path(f"tprof_N{n}/r{r}").rglob("*.db"))
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def groups(c):
    windows = c.execute("""SELECT value,startNs,endNs FROM PYTORCH_API p
        JOIN STRING_IDS ON name=id WHERE value LIKE '%W4A%' ORDER BY startNs""").fetchall()
    tasks = c.execute("""SELECT t.startNs,t.endNs,coalesce(s.value,h.value),t.streamId,t.rowid
    FROM TASK t LEFT JOIN COMPUTE_TASK_INFO q USING(globalTaskId)
    LEFT JOIN STRING_IDS s ON s.id=q.name JOIN STRING_IDS h ON h.id=t.taskType
    ORDER BY t.startNs""").fetchall()
    assert (
        len(tasks)
        == len(set(t[-1] for t in tasks))
        == c.execute("SELECT count(*) FROM TASK").fetchone()[0]
    )
    for name, start, end in windows:
        a = [t for t in tasks if int(t[0]) >= int(start) and int(t[1]) <= int(end)]
        yield name, (int(end) - int(start)) / 1000, a


def dur(t):
    return (int(t[1]) - int(t[0])) / 1000


def summarize():
    agg = collections.defaultdict(list)
    for n in (1, 64, 4096):
        for r in range(8):
            c = db(n, r)
            rows = list(groups(c))
            assert len(rows) == (8 if n == 1 else 4)
            for label, total, ts in rows:
                mh = [t for t in ts if "mega_mhc" in t[2]]
                mo = [t for t in ts if "mega_moe" in t[2]]
                mx = [t for t in ts if "DynamicMxQuant" in t[2]]
                cp = [t for t in ts if "MEMCPY" in t[2]]
                assert len(mo) == 10, (n, r, label, len(mo))
                if label.startswith("Graph"):
                    assert len(mh) == 10 and not mx and not cp
                    assert all(
                        int(x[1]) <= int(y[0]) and x[3] == y[3] for x, y in zip(mh, mo)
                    )
                else:
                    assert (
                        not mh
                        and len(mx) == (20 if label.endswith("A4") else 10)
                        and len(cp) == 2 * len(mx)
                    )
                vals = [sum(map(dur, t)) / 10 for t in [mh, mo, mx, cp]]
                if r == 0 and n == 64:
                    print(
                        label,
                        "rank0, 10 replays",
                        round(total, 3),
                        "us",
                        mo[4][:2],
                        mo[4][3],
                        dur(mo[4]),
                    )
                agg[label].append([total / 10, *vals, total / 10 - sum(vals)])
            c.close()
    print(
        "window, groups, wall, mhc, moe, mx, copy, remaining (us per call, median of 8x2 group means)"
    )
    for label, vals in agg.items():
        print(label, len(vals), *(round(statistics.median(a), 3) for a in zip(*vals)))


def ranges(v):
    return f"{min(v):.8f}..{max(v):.8f}"


def accuracy():
    data = [
        json.loads(s)
        for r in range(8)
        for s in Path(f"num-{r}.jsonl").read_text().splitlines()
    ]
    assert len(data) == 48
    print("48 observations, relative L2 / cosine")
    for k in data[0]:
        if k not in ("n", "shared_equal"):
            print(k, *(ranges([v[k][idx] for v in data]) for idx in (0, 1)))
    assert all(v["shared_equal"] for v in data)
    print("64 rows / rank")
    for k in ("original", "fixed_full"):
        print(k, *(ranges([v[k][idx] for v in data if v["n"] == 64]) for idx in (0, 1)))
    refs = [json.loads(Path(f"reference-{r}.json").read_text()) for r in range(8)]
    print("One active route, zero shared weights, 64 rows, relative L2")
    for k in refs[0]:
        print(k, ranges([r[k] for r in refs]))


if __name__ == "__main__":
    summarize()
    accuracy()


def ablation():
    data = [
        [
            json.loads(line)
            for line in Path(f"ablate-{r}.jsonl").read_text().splitlines()
        ]
        for r in range(8)
    ]
    print(
        "N  direct8 direct4 staged8 staged4  A4_direct% A4_staged%  direct_in_A4%  A4_faster_direct_trials direct_faster_A4_trials paired_direct_in_A4%"
    )
    for group in zip(*data, strict=True):
        assert len({x["n"] for x in group}) == 1
        rows = [
            [max(r["times"][j][i] for r in group) for i in range(4)] for j in range(12)
        ]
        a, b, c, d = [statistics.median(z) for z in zip(*rows)]
        print(
            group[0]["n"],
            *(
                round(x, 2)
                for x in (
                    a,
                    b,
                    c,
                    d,
                    100 * (1 - b / a),
                    100 * (1 - d / c),
                    100 * (1 - b / d),
                )
            ),
            sum(v[1] < v[0] for v in rows),
            sum(v[1] < v[3] for v in rows),
            round(statistics.median(100 * (1 - v[1] / v[3]) for v in rows), 2),
        )


if __name__ == "__main__":
    ablation()
