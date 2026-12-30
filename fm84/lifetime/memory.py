"""Extract allocation peaks and live tensors from each rank's MindStudio database."""

import csv
import re
import sqlite3
import sys
from pathlib import Path

MIB = 1 << 20


def inspect(db, out):
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    baseline = con.execute(
        "SELECT allocationTotalAllocated-size FROM OP_MEMORY ORDER BY allocationTime LIMIT 1"
    ).fetchone()[0]
    t, peak = con.execute(
        "SELECT allocationTime, allocationTotalAllocated FROM OP_MEMORY "
        "ORDER BY allocationTotalAllocated DESC, allocationTime LIMIT 1"
    ).fetchone()
    rows = con.execute(
        """SELECT value, size, allocationTime, releaseTime
           FROM OP_MEMORY JOIN STRING_IDS ON name=id
           WHERE size>=? AND allocationTime<=? AND (releaseTime>? OR releaseTime IS NULL)
           ORDER BY size DESC, allocationTime""",
        (10 * MIB, t, t),
    )
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["operator", "bytes", "start_ns_from_peak", "end_ns_from_peak"])
        for name, size, start, end in rows:
            assert re.fullmatch(r"(aten|npu)::[\w.]+", name), name
            writer.writerow([name, size, start - t, end - t if end else ""])
    con.close()
    return baseline, peak, peak - baseline


folder = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True)
with (dest / "allocated.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["rank", "before_bytes", "peak_bytes", "increment_bytes"])
    for rank in range(4):
        (db,) = folder.rglob(f"ascend_pytorch_profiler_{rank}.db")
        metrics = inspect(db, dest / f"live{rank}.csv")
        writer.writerow([rank, *metrics])
        print(rank, *(round(n / MIB, 2) for n in metrics))
