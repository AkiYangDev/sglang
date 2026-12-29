"""Read the unzipped vision-profile-sample archive, using Python 3."""

import csv
import json
import sys
from decimal import Decimal
from pathlib import Path
from statistics import median

base = Path(sys.argv[1])
export = base / "vision_ascend_pt" / "ASCEND_PROFILER_OUTPUT"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


trace = json.loads((export / "trace_view.json").read_text("utf8"), parse_float=Decimal)
start, end = next(
    (Decimal(e["ts"]), Decimal(e["ts"]) + e["dur"])
    for e in trace
    if e["name"] == "native_0_0"
)
tasks = [
    r
    for r in rows(export / "kernel_details.csv")
    if r["Stream ID"] == "121" and start <= Decimal(r["Start Time(us)"]) < end
]
for name, shape in [
    ("MatMulV2", "1564,1024;3072,1024;3072"),
    ("Transpose", "388,3,4,256;4"),
]:
    subset = [
        r
        for r in tasks
        if r["Name"].endswith(name) and r["Input Shapes"].strip('"') == shape
    ]
    assert len(subset) == 32
    print(name, subset[0]["Input Data Types"], subset[0]["Output Shapes"])
    for key in [
        "Duration(us)",
        "aic_mac_ratio",
        "aic_mte2_ratio",
        "aiv_vec_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
    ]:
        print(key, median(float(r[key]) for r in subset))
    if name == "MatMulV2":
        m, k, n = 1564, 1024, 3072
        flops = 2 * m * k * n
        size = 2 * (m * k + k * n + m * n) + 4 * n
        print(
            flops,
            size,
            flops / size,
            "FLOP/B",
            flops / (median(float(r["Duration(us)"]) for r in subset) * 1e6),
            "TFLOP/s",
        )
    else:
        size = 2 * 2 * 388 * 3 * 4 * 256
        print(
            size,
            size / (median(float(r["Duration(us)"]) for r in subset) * 1e3),
            "logical GB/s",
        )

timings = rows(base / "vision.csv")
for arm in ("before", "after"):
    times = [
        float(r["total_ms"])
        for r in timings
        if r["case"] == "cat" and r["variant"] == arm
    ]
    print(arm, len(times), median(times))


# Only the 64 residual updates. Exclude the standalone mean in both arms.
split = ["_add_square_kernel", "aclnnMean_ReduceMeanAiCore_ReduceMean", "_scale_kernel"]
for arm, stream, pattern in [(0, 121, split), (1, 134, ["_add_rmsnorm_kernel"])]:
    kernel_totals, group_totals = [], []
    for iteration in range(3):
        (marker,) = [e for e in trace if e["name"] == f"native_{arm}_{iteration}"]
        t = Decimal(marker["ts"])
        local = sorted(
            (
                e
                for e in trace
                if e["ph"] == "X"
                and e["tid"] == stream
                and t <= Decimal(e["ts"]) < t + marker["dur"]
            ),
            key=lambda e: Decimal(e["ts"]),
        )
        groups = [
            local[i : i + len(pattern)]
            for i in range(len(local))
            if [e["name"] for e in local[i : i + len(pattern)]] == pattern
        ]
        assert len(groups) == 64
        active = sum(e["dur"] for group in groups for e in group)
        spans = sum(
            Decimal(group[-1]["ts"]) + group[-1]["dur"] - Decimal(group[0]["ts"])
            for group in groups
        )
        kernel_totals.append(active)
        group_totals.append(spans)
        if iteration == 0:
            origin = Decimal(groups[0][0]["ts"])
            for event in groups[0]:
                print(
                    "first group (us)",
                    stream,
                    event["args"]["Task Id"],
                    Decimal(event["ts"]) - origin,
                    event["dur"],
                    event["name"],
                )
        print(marker["name"], "64 groups (us)", active, spans)
    print(
        "median across 3 windows (us): kernels",
        median(kernel_totals),
        "spans",
        median(group_totals),
    )
