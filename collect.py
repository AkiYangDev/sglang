import csv, pathlib, sys, json, re, statistics, tarfile, hashlib
from collections import Counter
from decimal import Decimal

k = sys.argv[1]
p = pathlib.Path("prof-" + k)
traces = sorted(p.rglob("kernel_details.csv"))
print(len(traces), str(traces[0]) if traces else "")
matched = {"decode": {}, "prefill": {}}
with tarfile.open(k + "-r0.tgz", "w:gz", compresslevel=3) as ar:
    for tab in traces:
        root = tab.parent
        info = next(root.parent.glob("profiler_info_*.json"))
        rank = int(info.stem.rsplit("_", 1)[-1])
        with tab.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        types = Counter(row["Type"] for row in rows)
        moe = [row for row in rows if re.search("mega_?moe", row["Type"], re.I)]
        if not moe:
            continue

        path = root / "trace_view.json"
        with path.open(encoding="utf-8-sig") as f:
            events = json.load(f, parse_float=Decimal)
        if isinstance(events, dict):
            events = events["traceEvents"]
        markers = Counter(
            e["name"]
            for e in events
            if e.get("ph") == "X" and e.get("name", "").startswith("step[")
        )
        order = [
            e["name"]
            for e in sorted(
                (
                    e
                    for e in events
                    if e.get("ph") == "X" and e.get("name", "").startswith("step[")
                ),
                key=lambda e: Decimal(e["ts"]),
            )
        ]
        skipped = []
        if any("EXTEND" in m for m in markers) and any("DECODE" in m for m in markers):
            # A separate trace already contains the complete ten-step Decode sample.
            # Retain only full leading Prefill steps. Verify the boundary by kernel variant.
            assert order[:4] == ["step[EXTEND bs=1 toks=128]"] * 4 and set(
                order[4:]
            ) == {"step[DECODE bs=2]"}
            assert len(moe) == 40 * len(order)
            assert {r["Type"] for r in moe[:160]}.isdisjoint(
                {r["Type"] for r in moe[160:]}
            )
            skipped = order[4:]
            moe = moe[:160]
            markers = Counter(order[:4])
        assert len(set(t["Stream ID"] for t in moe)) == 1
        lane = sorted(
            [r for r in rows if r["Stream ID"] == moe[0]["Stream ID"]],
            key=lambda r: Decimal(r["Start Time(us)"]),
        )
        spans = []
        seq = Counter()
        dur = []
        indices = []
        for i, r in enumerate(lane):
            if len(spans) == len(moe):
                break
            if not re.search("mega_?moe", r["Type"], re.I):
                continue
            left = next(
                (
                    j
                    for j in range(i - 1, max(-1, i - 52), -1)
                    if lane[j]["Type"] == "RmsNorm"
                ),
                None,
            )
            right = next(
                (
                    j
                    for j in range(i + 1, min(i + 52, len(lane)))
                    if lane[j]["Type"] == "MhcPost"
                ),
                None,
            )
            if left is None or right is None:
                continue
            seq[tuple(x["Type"] for x in lane[left + 1 : right])] += 1
            indices.append([left, i, right])
            dur.append([float(t["Duration(us)"]) for t in lane[left + 1 : right]])
            spans.append(
                float(
                    Decimal(lane[right]["Start Time(us)"])
                    - Decimal(lane[left]["Start Time(us)"])
                    - Decimal(lane[left]["Duration(us)"])
                )
            )
        stats = dict(
            dur=dur,
            indices=indices,
            types=types,
            markers=markers,
            device=moe[0]["Device_id"],
            tasks=len(rows),
            moe=len(moe),
            spans=spans,
            sequence=[(v, list(key)) for key, v in seq.items()],
            trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            csv_sha256=hashlib.sha256(tab.read_bytes()).hexdigest(),
        )
        stats["excluded_tail"] = skipped
        stage = "decode" if any("DECODE" in m for m in markers) else "prefill"
        if not markers:
            stage = "decode" if len(moe) in (400, 430, 440) else "prefill"
        assert rank not in matched[stage], (stage, rank, str(tab))
        matched[stage][rank] = stats
        if rank == 0:
            for f in (tab, path, root / "op_statistic.csv", info):
                if f.is_file():
                    ar.add(
                        f,
                        arcname=stage
                        + "/"
                        + k
                        + "_ascend_pt/"
                        + str(f.relative_to(root.parent)),
                    )
            print(markers, len(moe), len(spans), seq.most_common(1))
        del events
pathlib.Path(k + "-stats.json").write_text(json.dumps(matched, sort_keys=True))
print("ranks", {s: len(r) for s, r in matched.items()})
assert len(matched["decode"]) == 8
