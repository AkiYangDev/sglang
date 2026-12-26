"""Validate the three profiles and recompute latency independently of the profiler."""

import csv
import hashlib
import sqlite3
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
ENGINES = ("main53", "pr53", "vl53")


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


def windows(tag):
    path = (
        ROOT
        / (tag + "_ascend_pt")
        / "ASCEND_PROFILER_OUTPUT"
        / "ascend_pytorch_profiler.db"
    )
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    api = list(
        db.execute(
            """
        SELECT s.value, CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER) FROM PYTORCH_API p
        JOIN STRING_IDS s ON s.id = p.name
        WHERE s.value GLOB ? OR s.value IN ('host_prepare', 'vision_sync')
        ORDER BY 2
    """,
            (tag + "_*",),
        )
    )
    kernels = list(
        db.execute("""
        SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER), s.value, CAST(api.startNs AS INTEGER) FROM TASK t
        JOIN COMPUTE_TASK_INFO c USING (globalTaskId)
        JOIN STRING_IDS s ON s.id = c.opType
        JOIN CANN_API api ON api.connectionId=t.connectionId
        ORDER BY 1
    """)
    )
    assert (
        len(kernels)
        == db.execute(
            "SELECT count(*) FROM TASK JOIN COMPUTE_TASK_INFO USING(globalTaskId)"
        ).fetchone()[0]
    )
    db.close()
    for name, start, end in api:
        if not name.startswith(tag):
            continue
        stages = {
            k: (b - a) / 1e6 for k, a, b in api if k != name and start <= a < b <= end
        }
        # Assign by host launch to avoid device timestamp skew at request boundaries.
        busy = fia = matmul = count = 0
        last = 0
        for a, b, op, launch in kernels:
            if not start <= launch < end:
                continue
            assert a <= b
            busy += max(0, b - max(a, last))
            last = max(last, b)
            count += 1
            if op == "FusedInferAttentionScore":
                fia += b - a
            if op.startswith("MatMul"):
                matmul += b - a
        yield {
            "marker": name,
            "start_ns": start,
            "end_ns": end,
            "wall_ms": (end - start) / 1e6,
            "prepare_ms": stages["host_prepare"],
            "vision_sync_ms": stages["vision_sync"],
            "tasks": count,
            "active_ms": busy / 1e6,
            "fia_sum_ms": fia / 1e6,
            "matmul_sum_ms": matmul / 1e6,
        }


def main():
    samples = defaultdict(list)
    for row in rows("samples.csv"):
        assert (
            abs(
                float(row["prepare_ms"])
                + float(row["vision_sync_ms"])
                - float(row["total_ms"])
            )
            < 1e-8
        )
        samples[row["run"], row["case"]].append(float(row["total_ms"]))
    assert len(samples) == 60 and all(len(v) == 20 for v in samples.values())
    results = {(r["run"], r["case"]): r for r in rows("outputs.csv")}
    assert samples.keys() == results.keys()
    for (run, case), out in results.items():
        for field in ("image_sha256", "spans", "shape"):
            assert out[field] == results["main53", case][field]
        assert (
            out["embedding_sha256"]
            == results[run.removesuffix("rep"), case]["embedding_sha256"]
        )
        if run != "main53":
            continue
        print(case, end=" ")
        for tag in ENGINES:
            values = sorted(samples[tag, case] + samples[tag + "rep", case])
            print(
                tag,
                f"P50 {median(values):.2f} P95 {values[ceil(0.95 * len(values)) - 1]:.2f} ms",
                end=" ",
            )
        print()

    saved = {r["marker"]: r for r in rows("windows.csv")}
    measured = [w for t in ENGINES for w in windows(t)]
    assert len(measured) == len(saved) == 45
    for w in measured:
        assert {k: str(v) for k, v in w.items()} == saved[w["marker"]]
    shots = list(rows("screenshots.csv"))
    assert len(shots) == 15
    for shot in shots:
        name = shot["marker"]
        group = name.rsplit("_", 1)[0]
        assert float(saved[name]["wall_ms"]) == median(
            float(r["wall_ms"]) for n, r in saved.items() if n.startswith(group + "_")
        )
        assert (
            hashlib.sha256((ROOT / shot["file"]).read_bytes()).hexdigest()
            == shot["sha256"]
        )
    print("Verified 1200 samples, 45 profiled requests and 15 original screenshots.")


if __name__ == "__main__":
    main()
