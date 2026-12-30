from pathlib import Path
import json, csv, itertools, sys, hashlib

names = sys.argv[1:]


def read(p):
    return [
        (b["input_sha256"], i, r["output_ids"], r["meta_info"]["dp_rank"])
        for b in map(json.loads, open(p))
        for i, r in enumerate(b["rows"])
    ]


rows = []
with open("public/paired-outputs.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(
        ["run", "case", "batch_hash", "row", "dp_rank", "first_id", "output_sha256"]
    )
    for case in ["256-128", "256-1", "2048-1"]:
        rec = {k: read(Path(k) / (case + ".jsonl")) for k in names}
        for k, items in rec.items():
            for h, i, ids, rank in items:
                w.writerow(
                    [
                        k,
                        case,
                        h,
                        i,
                        rank,
                        ids[0],
                        hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    ]
                )
        for a, b in itertools.combinations(names, 2):
            pairs = list(zip(rec[a], rec[b]))
            assert all(x[:2] == y[:2] for x, y in pairs)
            rows.append(
                [
                    a,
                    b,
                    case,
                    len(pairs),
                    sum(x[2][0] == y[2][0] for x, y in pairs),
                    sum(x[2] == y[2] for x, y in pairs),
                    sum(x[3] == y[3] for x, y in pairs),
                ]
            )
with open("public/matches.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["left", "right", "case", "requests", "first_token", "exact", "same_dp"])
    w.writerows(rows)
