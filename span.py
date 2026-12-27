"""Inspect chronological device kernels in one exported profile, retaining original timestamps."""
import csv
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path


def task_timeline(path):
    with path.open(encoding="utf-8-sig") as f:
        tasks = list(csv.DictReader(f))
    for r in tasks:
        r["t"] = Decimal(r["Start Time(us)"].strip())
        r["d"] = Decimal(r["Duration(us)"].strip())
        r["end"] = r["t"] + r["d"]
    return sorted(tasks, key=lambda x: x["t"])


def summarize(path):
    tasks = task_timeline(path)
    def stats(name, rows):
        if not rows:
            return
        print(name, len(rows), "sum_us", sum(x["d"] for x in rows),
              "span_us", max(r["end"] for r in rows)-rows[0]["t"])
    print("Device",tasks[0]["Device_id"],len(tasks),"entries")
    for k in ("FusedInferAttentionScore","OffloadEntryGatherOps", "OffloadEntryGatherOps_4",
              "_engram_host_uva_gather_dequant_kernel",
              "_split_rotary_kernel","MegaMoe"):
        stats(k, [r for r in tasks if r["Type"] == k])
    q=[r for r in tasks if "4743,1024;3072,1024" in r["Input Shapes"] and "MatMul" in r["Type"]]
    down=[r for r in tasks if "4743,2816;1024,2816" in r["Input Shapes"] and "MatMul" in r["Type"]]
    if len(q)==len(down)==32:
        assert all(q[i]["t"] < down[i]["end"] for i in range(32))
        print("ViT QKV[0] start -> FC2[31] end (us)",down[-1]["end"]-q[0]["t"])
        stream = q[0]["Stream ID"]
        assert all(r["Stream ID"] == stream for r in q + down)
        block = [r for r in tasks if r["Stream ID"] == stream
                 and q[0]["t"] <= r["t"] <= down[-1]["t"]]
        assert block[0] == q[0] and block[-1] == down[-1]
        gaps = [b["t"] - a["end"] for a, b in zip(block, block[1:])]
        assert min(gaps) >= 0
        print("ViT stream", stream, "tasks", len(block), "sum_us",
              sum(r["d"] for r in block), "gap_us", sum(gaps))
    moe = [r for r in tasks if r["Type"] == "MegaMoe"]
    if len(moe) == 160:
        print("40 MoE layers x 4 steps. Decode step start spacing (us)",
              [str(moe[i + 40]["t"] - moe[i]["t"]) for i in (40, 80)])
    print("attention", Counter(r["Type"] for r in tasks if "attention" in r["Type"].lower()).most_common(6))


if __name__=="__main__":
    for path in Path(sys.argv[1]).rglob("kernel_details.csv"):
        summarize(path)
