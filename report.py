"""Read the paired request records. Publish only timing, counts and fingerprints."""

import csv
import hashlib
import json
import re
import sys
import statistics as st
from pathlib import Path
from collections import Counter

cases = [(256, 128), (256, 1), (2048, 1)]
names = sys.argv[1:] or ["base1", "gate1", "moe1", "stack1", "ref2", "stack2"]
dest = Path("public")
dest.mkdir(exist_ok=True)


def write(path, rows):
    if rows:
        with (dest / path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


raw, tab, hbm, ranks, sample = [], [], [], [], []
for size, length in cases:
    for tag in names:
        root = Path(tag)
        path = root / f"{size}-{length}.jsonl"
        batches = [json.loads(x) for x in path.read_text().splitlines()]
        assert len(batches) == 12 and all(len(b["rows"]) == 16 for b in batches)
        rows = [r for b in batches for r in b["rows"]]
        meta = [r["meta_info"] for r in rows]
        assert all(
            (
                m["prompt_tokens"],
                m["completion_tokens"],
                m["cached_tokens"],
                m.get("num_retractions", 0),
                m["finish_reason"]["type"],
            )
            == (size, length, 0, 0, "length")
            for m in meta
        )
        assert all(len(r["output_ids"]) == length for r in rows)
        hashes = [(b["seed"], b["input_sha256"]) for b in batches]
        if tag == names[0]:
            ref = rows
            orig = hashes
        assert hashes == orig
        fmatch = sum(
            a["output_ids"][0] == b["output_ids"][0] for a, b in zip(rows, ref)
        )
        match = sum(a["output_ids"] == b["output_ids"] for a, b in zip(rows, ref))
        times = [b["seconds"] for b in batches]
        for b in batches:
            raw.append(
                dict(
                    run=tag,
                    prompt=size,
                    output=length,
                    seed=b["seed"],
                    inputs_sha256=b["input_sha256"],
                    batch=len(b["rows"]),
                    seconds=b["seconds"],
                    e2e_ms=st.mean(r["meta_info"]["e2e_latency"] for r in b["rows"])
                    * 1000,
                )
            )
        tps = (size if length == 1 else length) * 192 / sum(times)
        e2e = st.mean(m["e2e_latency"] for m in meta) * 1000
        # Non-streaming. Do not label these two intervals as observed client TTFT/TPOT.
        tail = (
            st.mean(
                m["response_sent_to_client_ts"] - m["prefill_finished_time"]
                for m in meta
            )
            * 1000
        )
        assert 0 <= tail < e2e
        row = dict(
            run=tag,
            prompt=size,
            output=length,
            requests=len(rows),
            failed=0,
            cached=0,
            retracted=0,
            unit="input" if length == 1 else "output",
            tok_s=round(tps, 3),
            per_device=round(tps / 8, 3),
            batch_mean_ms=round(1000 * st.mean(times), 3),
            batch_median_ms=round(1000 * st.median(times), 3),
            e2e_ms=round(e2e, 3),
            post_prefill_to_send_per_token_ms=round(tail / (length - 1), 4)
            if length > 1
            else "",
            first_match=fmatch,
            full_match=match,
        )
        tab.append(row)
        print(size, length, tag, round(tps, 2), round(e2e, 2), fmatch, match)
for tag in names:
    root = Path(tag)
    s = (root / "server.log").read_text(errors="replace")
    assert s.count("Capture target decode NPU graph end") == 8
    by_case = {"2048x1": [], "256x1": [], "256x128": []}
    for line in (root / "hbm.dat").read_text().splitlines():
        ts, count, *values = line.split()
        count = int(count)
        if 2 <= count < 14:
            case = "2048x1"
        elif 16 <= count < 28:
            case = "256x1"
        elif 31 <= count < 43:
            case = "256x128"
        else:
            continue
        assert len(values) == 8
        by_case[case].append(list(map(int, values)))
        sample.append(
            dict(
                run=tag,
                case=case,
                complete_batches_including_warmups=count,
                **{f"card{i}_MB": v for i, v in enumerate(values)},
            )
        )
    for case, values in by_case.items():
        if values:
            hbm.append(
                dict(
                    run=tag,
                    case=case,
                    polls=len(values),
                    avg_device_MB=round(st.mean(st.mean(row) for row in values), 2),
                    max_device_MB=max(map(max, values)),
                )
            )
    stats = root / f"{tag}-stats.json"
    if not stats.exists():
        continue
    for stage, items in json.loads(stats.read_text()).items():
        if not items:
            continue
        assert len(items) == 8, (stage, items.keys())
        for rank, data in items.items():
            spans = data["spans"]
            assert len(spans) == data["moe"] > 0, (
                tag,
                stage,
                rank,
                len(spans),
                data["moe"],
            )
            counts = data["types"]
            gate = sum(v for k, v in counts.items() if re.search("mega_?gate", k, re.I))
            ranks.append(
                dict(
                    run=tag,
                    stage=stage,
                    rank=rank,
                    moe=len(spans),
                    gate=gate,
                    steps=json.dumps(data["markers"]),
                    mean_us=st.mean(spans),
                    median_us=st.median(spans),
                    csv_sha256=data["csv_sha256"],
                    trace_sha256=data["trace_sha256"],
                )
            )
        print(
            tag,
            stage,
            len(spans),
            gate,
            round(st.mean(r["mean_us"] for r in ranks[-8:]), 2),
        )
write("batches.csv", raw)
write("requests.csv", tab)
write("hbm.csv", hbm)
write("hbm-samples.csv", sample)
write("ranks.csv", ranks)
