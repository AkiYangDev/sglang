"""Recompute the stage and operator differences from the extracted profiles."""

import hashlib
import sqlite3
from statistics import mean

from verify import ENGINES, ROOT, rows


def kernels(tag):
    path = (
        ROOT
        / (tag + "_ascend_pt")
        / "ASCEND_PROFILER_OUTPUT"
        / "ascend_pytorch_profiler.db"
    )
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    tasks = list(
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
    return tasks


def check_blocks():
    traces = {t: kernels(t) for t in ENGINES}
    windows = {w["marker"]: w for w in rows("windows.csv")}
    for sample in rows("kernel-groups.csv"):
        marker = sample["marker"]
        w = windows[marker]
        tasks = [
            (a, z, op, shape)
            for launch, a, z, op, _, shape in traces[marker[:4]]
            if int(w["start_ns"]) <= launch < int(w["end_ns"])
        ]
        assert len(tasks) == int(sample["tasks"])
        qkv = [
            i
            for i, (_, _, op, shape) in enumerate(tasks)
            if op.startswith("MatMul") and "3072,1024" in shape
        ]
        fia = [i for i, r in enumerate(tasks) if r[2] == "FusedInferAttentionScore"]
        assert len(qkv) == len(fia) == 32
        # Exclude the projection and attention and the initial standalone normalization.
        groups = {
            "rope": [r for a, z in zip(qkv, fia) for r in tasks[a + 1 : z]],
            "norm": [
                r
                for r in tasks[qkv[0] :]
                if r[2] in ("_add_rmsnorm_kernel", "Add", "RmsNorm")
            ],
            "activation": [r for r in tasks if r[2] in ("_silu_mul_kernel", "SwiGlu")],
            "fia": [tasks[i] for i in fia],
        }
        for key, group in groups.items():
            if key + "_count" in sample:
                assert len(group) == int(sample[key + "_count"])
            assert sum(z - a for a, z, *_ in group) / 1e6 == float(sample[key + "_ms"])
    for shot in rows("kernel-shots.csv"):
        assert (
            hashlib.sha256((ROOT / shot["file"]).read_bytes()).hexdigest()
            == shot["sha256"]
        )
        assert any(
            a == int(shot["start_ns"]) and name == shot["kernel"]
            for _, a, _, _, name, _ in traces[shot["marker"][:4]]
        )


def check_stages():
    samples = list(rows("samples.csv"))
    for row in rows("stage-deltas.csv"):

        def average(tag, key, case=row["case"]):
            return mean(
                float(s[key])
                for s in samples
                if s["case"] == case and s["run"].startswith(tag)
            )

        def saved(key):
            return average("vl50", key) - average("sg50", key)

        for key in ("prepare", "vision_sync", "total"):
            assert round(saved(key + "_ms"), 4) == float(row[key + "_saved_ms"])
        assert round(100 * saved("prepare_ms") / saved("total_ms"), 1) == float(
            row["prepare_share_pct"]
        )


if __name__ == "__main__":
    check_blocks()
    check_stages()
    print("Verified stage deltas, 12 block profiles and six device timelines.")
