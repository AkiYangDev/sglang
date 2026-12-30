import sys, json, csv, hashlib, statistics
from pathlib import Path

p = Path("public")
d = Path(sys.argv[1] if len(sys.argv) > 1 else "stackDiag1")
routes = list(map(json.loads, (d / "routes.jsonl").read_text().splitlines()))
assert len(routes) == len(set(r["layer"] for r in routes))
cols = [
    "layer",
    "hash",
    "logits",
    "rows",
    "same_ids",
    "same_order",
    "native_bf16",
    "native_fp32",
    "mega_bf16",
    "mega_fp32",
    "explained",
    "near_tie",
    "rounded_equal",
    "ordinary_sum",
    "gate_sum",
    "native_bf16_err",
    "native_fp32_err",
    "mega_bf16_err",
    "mega_fp32_err",
    "fp32_margin",
]
with (p / "same-input-routes.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(routes)
print(
    "layers",
    len(routes),
    "logits",
    set(x["logits"] for x in routes),
    "hash",
    sum(x["hash"] for x in routes),
)
print({k: sum(x.get(k, 0) for x in routes if not x["hash"]) for k in cols[3:13]})
print(
    {
        k: [
            round(statistics.mean(x[k][0] for x in routes), 9),
            round(max(x[k][1] for x in routes), 8),
        ]
        for k in cols[13:19]
    }
)
print("min_rows", min(x["rows"] for x in routes))
examples = [{"layer": x["layer"], **x["example"]} for x in routes if "example" in x]
with (p / "route-examples.csv").open("w", newline="") as f:
    if examples:
        writer = csv.DictWriter(f, fieldnames=examples[0])
        writer.writeheader()
        writer.writerows(examples)
print(
    "sample",
    next(((x["layer"], x.get("example")) for x in routes if "example" in x), None),
)


def read(file):
    return [
        (b["input_sha256"], i, r["meta_info"]["dp_rank"], r["output_ids"][0])
        for b in map(json.loads, file.read_text().splitlines())
        for i, r in enumerate(b["rows"])
    ]


old = read(Path("base1/256-1.jsonl"))
new = read(Path("stack2/256-1.jsonl"))
vals = {k: read(d / (k + ".jsonl")) for k in ["native", "fp32", "rounded", "fused"]}
all_runs = dict(base1=old, stack2=new, **vals)
for k, v in all_runs.items():
    assert len(v) == 192 and all(i[:3] == j[:3] for i, j in zip(v, old))
    print(k, {name: sum(a == b for a, b in zip(v, r)) for name, r in all_runs.items()})
with (p / "route-controls.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["batch_sha256", "row", "dp_rank", *all_runs])
    for i, x in enumerate(old):
        w.writerow([*x[:3], *(r[i][-1] for r in all_runs.values())])
assert "DIAG DONE" in (d / "client.log").read_text()
(p / "route-client.log").write_bytes((d / "client.log").read_bytes())
