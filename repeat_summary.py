import json, hashlib, itertools, csv, sys
from pathlib import Path

names = sys.argv[1:] or ["baseOrig1", "baseFixed1", "stackFixed1"]


def rows(tag, i):
    d = Path(tag)
    assert "REPEAT DONE" in (d / "client.log").read_text()
    log = (d / "server.log").read_text(errors="replace")
    assert log.count("Capture target decode NPU graph end") == 8
    if "Fixed" in tag:
        assert "c53d39d20837cb936c512745df4d60dab96d8d163c6b629acf89dacf50492980" in log
    items = []
    for b in map(json.loads, (d / f"pass{i}.jsonl").read_text().splitlines()):
        for j, row in enumerate(b["rows"]):
            m = row["meta_info"]
            assert (
                m["cached_tokens"] == 0
                and not m["num_retractions"]
                and m["completion_tokens"] == 12
            )
            assert (
                len(row["output_ids"]) == 12 and m["finish_reason"]["type"] == "length"
            )
            items.append(
                (
                    b["seed"],
                    b["input_sha256"],
                    j,
                    m["prompt_tokens"],
                    m["dp_rank"],
                    row["output_ids"][0],
                    hashlib.sha256(json.dumps(row["output_ids"]).encode()).hexdigest(),
                )
            )
    assert len(items) == 96
    return items


p = Path("public")
runs = {(k, i): rows(k, i) for k in names for i in range(2)}
with (p / "repeats.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "run",
            "pass",
            "seed",
            "batch_sha256",
            "row",
            "tokens",
            "dp_rank",
            "first_token",
            "output_sha256",
        ]
    )
    for (k, i), items in runs.items():
        w.writerows((k, i, *u) for u in items)
results = []
for (a, i), (b, j) in itertools.combinations(runs, 2):
    if a != b and i != j:
        continue
    pairs = list(zip(runs[a, i], runs[b, j]))
    assert all(x[:4] == y[:4] for x, y in pairs)
    for length in [256, 259, None]:
        filtered = [(x, y) for x, y in pairs if length is None or x[3] == length]
        result = [
            a,
            i,
            b,
            j,
            length or "all",
            len(filtered),
            *(sum(x[col] == y[col] for x, y in filtered) for col in [4, 5, 6]),
        ]
        results.append(result)
        if length is None:
            print(*result)
with (p / "repeat-matches.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "run_a",
            "pass_a",
            "run_b",
            "pass_b",
            "tokens",
            "count",
            "same_rank",
            "first_match",
            "exact",
        ]
    )
    w.writerows(results)
for k in names:
    raw = (Path(k) / "client.log").read_bytes()
    assert len(raw.splitlines()) == 15
    (p / (k + "-client.log")).write_bytes(raw)
