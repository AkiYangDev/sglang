"""Reproduce the paired CPU and NPU spans in the published sg-r0.zip capture."""

import argparse
import csv
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("spans.csv")
FIA = "FusedInferAttentionScore"
PROJ = "aclnnAddmm_MatMulV3Common_MatMulV3"


def one(matches):
    match, = matches
    return match


def extract(db):
    # Convert TEXT timestamps to integers before subtracting the reference.
    tasks = list(db.execute("""
        SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER),
               t.globalTaskId, t.connectionId, s.value
        FROM TASK t LEFT JOIN COMPUTE_TASK_INFO i USING(globalTaskId)
        LEFT JOIN STRING_IDS s ON s.id = i.name
        WHERE t.streamId = 57 ORDER BY 1
    """))
    api = list(db.execute("""
        SELECT CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER),
               p.globalTid, s.value, m.connectionId
        FROM PYTORCH_API p JOIN STRING_IDS s ON p.name = s.id
        LEFT JOIN CONNECTION_IDS m ON m.id = p.connectionId
        WHERE s.value IN ('aten::linear','npu::npu_fused_infer_attention_score',
                          'aclnnAddmm','aclnnFusedInferAttentionScoreV5')
           OR s.value LIKE 'Enqueue@aclnn%' OR s.value LIKE 'Dequeue@aclnn%'
    """))

    def nested(inner, outer):
        return (inner[2] == outer[2] and outer[0] <= inner[0]
                and inner[1] <= outer[1])

    def spans(task, name, outer_name):
        # The inner aclnn call maps to TASK. Enqueue and Dequeue share
        # a separate connection, so locate Enqueue inside the same call.
        call = one(r for r in api if r[3:] == (name, task[3]))
        host = one(r for r in api if r[3] == outer_name and nested(call, r))
        put = one(r for r in api if r[3] == "Enqueue@" + name and nested(r, call))
        get = one(r for r in api if r[3:] == ("Dequeue@" + name, put[4]))
        if get[2] == put[2] or put[4] is None:
            raise ValueError("Unexpected queue trace")
        return {"host": host, "put": put, "get": get, "device": task}

    workspace = list(db.execute("""
        SELECT CAST(c.startNs AS INTEGER), CAST(c.endNs AS INTEGER), c.globalTid
        FROM CANN_API c JOIN STRING_IDS s ON s.id = c.name
        WHERE s.value = 'aclnnInnerFusedInferAttentionScoreGetWorkspaceSize'
    """))
    rows = []
    for idx, task in enumerate(tasks):
        if task[4] != FIA:
            continue
        proj = tasks[idx + 1]
        if proj[4] != PROJ:
            raise ValueError(f"Unexpected successor of task {task[2]}")
        attention = spans(task, "aclnnFusedInferAttentionScoreV5",
                          "npu::npu_fused_infer_attention_score")
        linear = spans(proj, "aclnnAddmm", "aten::linear")
        if attention["host"][2] != linear["host"][2]:
            raise ValueError("Different calling threads")
        prev = tasks[idx - 1]
        if prev[4] != "_split_rotary_kernel" or prev[1] >= task[0]:
            raise ValueError("Unexpected predecessor")
        others, = db.execute("""
            SELECT count(*) FROM TASK
            WHERE CAST(startNs AS INTEGER) < ? AND CAST(endNs AS INTEGER) > ?
        """, (task[0], prev[1])).fetchone()
        row = {"pair": len(rows) + 1, "fia_task": task[2], "proj_task": proj[2]}
        row["other_tasks_in_gap"] = others
        attention["rotary"] = prev
        attention["workspace"] = one(w for w in workspace if nested(w, attention["host"]))
        for op, events in [("fia", attention), ("proj", linear)]:
            for label, event in events.items():
                row[f"{op}_{label}_start"] = event[0] - task[0]
                row[f"{op}_{label}_end"] = event[1] - task[0]
        rows.append(row)
    if len(rows) != 32:
        raise ValueError(f"Expected 32 pairs in this capture, found {len(rows)}")
    return rows


def intersection(r):
    start = max(r["proj_host_start"], r["fia_device_start"])
    end = min(r["proj_host_end"], r["fia_device_end"])
    return max(0, end - start)


def report(rows):
    sample = rows[15]
    print("pair 16, stream 57, microseconds relative to NPU attention start")
    print("event            start       end  duration")
    for label in ("fia_rotary", "fia_host", "fia_workspace", "fia_put", "fia_get", "fia_device",
                  "proj_host", "proj_put", "proj_get", "proj_device"):
        a, b = sample[label + "_start"], sample[label + "_end"]
        print(f"{label:13} {a/1000:8.3f} {b/1000:9.3f} {(b-a)/1000:9.3f}")
    overlaps = [intersection(r) for r in rows]
    lengths = [r["proj_host_end"] - r["proj_host_start"] for r in rows]
    gaps = [r["proj_device_start"] - r["fia_device_end"] for r in rows]
    print(f"pairs={len(rows)}  overlap={sum(x > 0 for x in overlaps)}  "
          f"fully_inside={sum(x == y for x, y in zip(overlaps, lengths))}")
    print(f"intersection_us={sum(overlaps)/1000:.3f}  "
          f"projection_host_us={sum(lengths)/1000:.3f}")
    before = [-r["fia_rotary_end"] for r in rows]
    print(f"pre_fia_gap_ns  min={min(before)}  median={median(before):g}  max={max(before)}")
    print(f"pre_fia_total_us={sum(before)/1000:.3f}  "
          f"other_tasks={sum(r['other_tasks_in_gap'] for r in rows)}")
    for field in ["host", "workspace", "put"]:
        inside = sum(max(0, min(0, r[f"fia_{field}_end"])
                         - max(r["fia_rotary_end"], r[f"fia_{field}_start"])) for r in rows)
        print(f"{field}_inside_pre_fia_us={inside/1000:.3f}")
    print(f"post_fia_gap_ns  min={min(gaps)}  median={median(gaps):g}  max={max(gaps)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="sg-r0.zip")
    args = parser.parse_args()
    with DATA.open(newline="", encoding="utf-8") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if args.verify:
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.verify) as z:
            db_path = Path(z.extract("sgeq/ascend_pytorch_profiler_0.db", tmp))
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
                if extract(db) != rows:
                    raise ValueError("Profiler events differ from spans.csv")
        print("DB matches spans.csv")
    report(rows)
