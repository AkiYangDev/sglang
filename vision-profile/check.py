"""Recompute the article's six profiling windows and independent latency samples."""
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
EXPORT = HERE / "vision_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
MEAN = "aclnnMean_ReduceMeanAiCore_ReduceMean"
SPLIT = ["_add_square_kernel", MEAN, "_scale_kernel"]
FUSED = ["_add_rmsnorm_kernel"]


def ns(value):
    # Absolute timestamps lose low bits when parsed as binary floating point.
    return int(Decimal(str(value)) * 1000)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_trace():
    with (EXPORT / "trace_view.json").open(encoding="utf-8") as source:
        events = json.load(source, parse_float=Decimal)
    markers, tasks = [], []
    for event in events:
        if event["ph"] != "X":
            continue
        name = event["name"]
        start, duration = ns(event["ts"]), ns(event["dur"])
        if name.startswith("native_"):
            markers.append((start, start + duration, name))
        else:
            tasks.append((start, duration, name, event["tid"], event["args"]["Task Id"]))
    details = Counter(
        (ns(r["Start Time(us)"]), ns(r["Duration(us)"]), r["Name"],
         int(r["Stream ID"]), int(r["Task ID"]))
        for r in read_csv(EXPORT / "kernel_details.csv")
        if r["Stream ID"] in {"47", "121", "134"}
    )
    assert not Counter(tasks) - details
    assert len(markers) == 6 and len(tasks) == 3696
    return sorted(markers), sorted(tasks)


def profile():
    markers, tasks = read_trace()
    totals = defaultdict(list)
    for start, end, label in markers:
        _, arm, index = label.split("_")
        rows = [t for t in tasks if start <= t[0] < end]
        counts = Counter(t[2] for t in rows)
        assert sum(v for k, v in counts.items() if "FusedInferAttentionScore" in k) == 32
        # Find whole runs of consecutive tasks on the stream of this vision graph.
        stream = 121 if arm == "0" else 134
        pattern = SPLIT if arm == "0" else FUSED
        local = [t for t in rows if t[3] == stream]
        runs = []
        for i in range(len(local)):
            group = local[i:i + len(pattern)]
            if [t[2] for t in group] == pattern:
                runs.append(group)
        assert len(runs) == 64 and counts[MEAN] == (65 if arm == "0" else 1)
        norm_ns = sum(t[1] for t in rows if t[2] in SPLIT + FUSED)
        totals[arm].append(norm_ns)
        print(f"{label}  marker={(end-start)/1e6:.5f} ms  tasks={len(rows)}  "
              f"mean={counts[MEAN]}  groups={len(runs)}  norm={norm_ns/1e6:.5f} ms")
        if index == "0":
            for t, duration, name, sid, task_id in runs[0]:
                print(f"  stream={sid} task={task_id} start={t} ns {duration/1000:.2f} us {name}")
            group = runs[0]
            span = group[-1][0] + group[-1][1] - group[0][0]
            print(f"  first group: sum={sum(t[1] for t in group)/1000:.2f} us "
                  f"span={span/1000:.2f} us")
    for arm in ("0", "1"):
        print(f"arm {arm}: median norm sum = {median(totals[arm])/1e6:.5f} ms")


def latency():
    groups = defaultdict(list)
    for r in read_csv(HERE / "vision.csv"):
        groups[r["case"], r["variant"]].append(float(r["total_ms"]))
    for case in ("cat", "dog", "large"):
        old, new = (groups[case, arm] for arm in ("before", "after"))
        assert len(old) == len(new) == 14
        a, b = median(old), median(new)
        print(f"{case}: {a:.5f} -> {b:.5f} ms  saved={a-b:.5f} ms  reduction={1-b/a:.2%}")


if __name__ == "__main__":
    profile()
    latency()
