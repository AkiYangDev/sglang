"""Recover one rank's 32 vision attention tasks from the published #88 zip."""

import csv
import io
import json
import sys
import zipfile
from decimal import Decimal
from statistics import median

root = "vision-profile/vision_ascend_pt/ASCEND_PROFILER_OUTPUT/"
with zipfile.ZipFile(sys.argv[1]) as archive:
    trace = json.loads(archive.read(root + "trace_view.json"), parse_float=Decimal)
    with archive.open(root + "kernel_details.csv") as f:
        kernels = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))

for marker in sorted(
    (e for e in trace if e["name"].startswith("native_0_")), key=lambda e: e["name"]
):
    start = Decimal(marker["ts"])
    end = start + marker["dur"]
    rows = [
        r
        for r in kernels
        if r["Stream ID"] == "121" and start <= Decimal(r["Start Time(us)"]) < end
    ]
    attention = [r for r in rows if r["Type"] == "FusedInferAttentionScore"]
    durations = [Decimal(r["Duration(us)"]) for r in attention]
    assert len(attention) == 32
    assert all(
        r["Input Shapes"].strip('"').split(";")[:3] == ["1564,4,64"] * 3
        for r in attention
    )
    assert all(
        r["Output Shapes"].strip('"').split(";")[0] == "1564,4,64" for r in attention
    )
    if marker["name"] == "native_0_0":
        r = attention[0]
        for key in [
            "Name",
            "Stream ID",
            "Task ID",
            "Input Shapes",
            "Output Shapes",
            "Duration(us)",
        ]:
            print(key, r[key])
    print(
        marker["name"],
        "count",
        len(attention),
        "median_us",
        median(durations),
        "sum_us",
        sum(durations),
    )
