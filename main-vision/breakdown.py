"""Check task boundaries, per-request totals, screenshots and the two latency baselines."""

import hashlib
import sqlite3
from statistics import mean, median

from verify import ENGINES, ROOT, rows

# In these captures, match the two residual paths immediately after the
# attention output and MLP down projections. Skip the initial norm and QKV cast.
NORMS = {
    "main53": [
        "Add",
        "Cast",
        "Pows",
        "ReduceMean",
        "Add",
        "Rsqrt",
        "Mul",
        "Mul",
        "Cast",
    ],
    "pr53": ["_add_rmsnorm_kernel"],
    "vl53": ["Add", "RmsNorm"],
}


def compute_tasks(tag):
    path = (
        ROOT
        / (tag + "_ascend_pt")
        / "ASCEND_PROFILER_OUTPUT"
        / "ascend_pytorch_profiler.db"
    )
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    result = list(
        db.execute("""
        SELECT CAST(api.startNs AS INTEGER), CAST(t.startNs AS INTEGER),
               CAST(t.endNs AS INTEGER), op.value, name.value, shape.value
        FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
        JOIN STRING_IDS op ON op.id=c.opType
        JOIN STRING_IDS name ON name.id=c.name
        LEFT JOIN STRING_IDS shape ON shape.id=c.inputShapes
        JOIN CANN_API api ON t.connectionId=api.connectionId ORDER BY 2
    """)
    )
    db.close()
    return result


def count_groups(tag, window, trace):
    tasks = [
        (a, z, op, name, shape)
        for launch, a, z, op, name, shape in trace
        if int(window["start_ns"]) <= launch < int(window["end_ns"])
    ]
    assert len(tasks) == int(window["tasks"])
    attention = [i for i, t in enumerate(tasks) if t[2] == "FusedInferAttentionScore"]
    row = {"marker": window["marker"], "tasks": len(tasks), "fia_count": len(attention)}
    if window["marker"].split("_")[1] not in ("single", "large"):
        return row
    products = [i for i, t in enumerate(tasks) if t[2].startswith("MatMul")]
    qkv = [i for i in products if "3072,1024" in tasks[i][4]]
    assert len(qkv) == len(attention) == 32
    groups = {"rope": [], "residual_norm": [], "activation": []}
    signature = NORMS[tag]
    for q, fi in zip(qkv, attention, strict=True):
        start = products.index(q)
        output, up, down = products[start + 1 : start + 4]
        assert q < fi < output < up < down
        groups["rope"].extend(tasks[q + 1 : fi])
        for projection in (output, down):
            group = tasks[projection + 1 : projection + 1 + len(signature)]
            assert [task[2] for task in group] == signature
            groups["residual_norm"].extend(group)
        groups["activation"].extend(tasks[up + 1 : down])
    for name, group in groups.items():
        row[name + "_count"] = len(group)
        row[name + "_ms"] = sum(z - a for a, z, *_ in group) / 1e6
    return row


def stage_means():
    samples = list(rows("samples.csv"))
    for case in dict.fromkeys(r["case"] for r in samples):
        for tag in ENGINES:
            batch = [
                r
                for r in samples
                if r["case"] == case and r["run"].removesuffix("rep") == tag
            ]
            assert len(batch) == 40
            totals = sorted(float(r["total_ms"]) for r in batch)
            values = {
                "case": case,
                "engine": tag,
                "p50_ms": median(totals),
                "p95_ms": totals[37],
            }
            for col in ("prepare_ms", "vision_sync_ms", "total_ms"):
                values["mean_" + col] = mean(float(r[col]) for r in batch)
            yield values


def main():
    expected = {r["marker"]: r for r in rows("task-groups.csv")}
    shots = list(rows("kernel-shots.csv"))
    assert len(shots) == 9
    for tag in ENGINES:
        trace = compute_tasks(tag)
        for w in rows("windows.csv"):
            if not w["marker"].startswith(tag + "_"):
                continue
            record = count_groups(tag, w, trace)
            ref = expected.pop(w["marker"])
            assert all(str(v) == ref[k] for k, v in record.items())
        for shot in shots:
            if not shot["file"].startswith(tag + "-"):
                continue
            assert any(
                a == int(shot["start_ns"]) and name == shot["kernel"]
                for _, a, _, _, name, _ in trace
            )
            assert (
                hashlib.sha256((ROOT / shot["file"]).read_bytes()).hexdigest()
                == shot["sha256"]
            )
    assert not expected
    for row, ref in zip(stage_means(), rows("latency.csv"), strict=True):
        assert all(str(v) == ref[k] for k, v in row.items())
    print("Verified 45 task groups, 9 device views and stage timings for 30 cases.")


if __name__ == "__main__":
    main()
