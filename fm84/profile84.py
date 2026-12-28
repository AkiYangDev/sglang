"""Count device tasks on each rank. Sums of durations are not wall times."""

import csv, sys
from pathlib import Path

files = sorted(Path(sys.argv[1]).rglob("kernel_details.csv"))
assert len(files) == 4
for f in files:
    with f.open(encoding="utf-8-sig") as src:
        rows = sorted(csv.DictReader(src), key=lambda x: float(x["Start Time(us)"]))
    print("device", rows[0]["Device_id"], "tasks", len(rows))
    for label, fragment in [
        ("ViT_FIA", "FusedInferAttentionScore"),
        ("QLI", "Quant_lightning_indexer"),
        ("QSLI", "QuantSparseLightningIndexer"),
        ("Engram", "OffloadEntryGatherOps"),
        ("prefill_MoE", "MegaMoe"),
        ("decode_MC2", "MoeDistributeDispatch"),
    ]:
        matches = [x for x in rows if fragment in x["Type"]]
        if not matches:
            continue
        times = [float(x["Duration(us)"]) for x in matches]
        span = (
            float(matches[-1]["Start Time(us)"])
            + times[-1]
            - float(matches[0]["Start Time(us)"])
        )
        print(
            label,
            len(matches),
            "sum_us",
            round(sum(times), 2),
            "span_us",
            round(span, 2),
        )
