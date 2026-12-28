"""Recover the cat-image operations in the three archived rank-0 traces.

Run without arguments for the included CSV, or pass the directory containing
sg-default-r0.zip, sg-r0.zip and vl-r0.zip to rebuild and check that excerpt.
"""

import csv
import sqlite3
import sys
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

POLICIES = ("sg-default", "sg", "vl")
CSV = Path(__file__).with_name("image-rows.csv")
TASKS = """
SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER), name.value,
       src.value, dst.value
FROM TASK t
JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId
JOIN STRING_IDS name ON c.name = name.id
LEFT JOIN STRING_IDS src ON c.inputShapes = src.id
LEFT JOIN STRING_IDS dst ON c.outputShapes = dst.id
ORDER BY CAST(t.startNs AS INTEGER), t.globalTaskId
"""
HOST = """
SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER), s.value
FROM PYTORCH_API t JOIN STRING_IDS s ON t.name = s.id
WHERE s.value IN ('aten::cat', 'aten::copy_', 'aten::embedding',
                  'aten::narrow', 'aten::index_put_')
  AND CAST(t.startNs AS INTEGER) BETWEEN ? AND ?
ORDER BY CAST(t.startNs AS INTEGER)
"""


def extract(directory, policy):
    archive = directory / f"{policy}-r0.zip"
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        db = Path(tmp) / "worker.db"
        db.write_bytes(z.read(next(n for n in z.namelist() if n.endswith(".db"))))
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
            tasks = list(con.execute(TASKS))
            fia = [i for i, t in enumerate(tasks) if t[2] == "FusedInferAttentionScore"]
            assert len(fia) == 32
            assert all("1564,16,64" in tasks[i][3] for i in fia)
            # The last visual attention is the anchor, not the end of the ViT.
            tail = tasks[fia[-1] + 1 :]
            begin = tasks[fia[-1]][1]
            pattern = ("228,5120;206,5120" if policy == "vl" else '"206,5120"')
            end = next(
                b for a, b, name, src, dst in tail
                if (name.startswith("aclnnInplaceCopy") or "IndexPutV2" in name)
                and pattern in (src or "")
            )
            for a, b, name, src, dst in tail:
                if a >= end:
                    break
                yield (policy, "NPU", a - begin, b - begin, name,
                       (src or "").strip('"'), (dst or "").strip('"'))
            for a, b, name in con.execute(HOST, (begin, end)):
                yield policy, "host", a - begin, b - begin, name, "", ""


def report(rows):
    for policy in POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        device = [r for r in group if r["track"] == "NPU"]
        projection = [r for r in device if r["outputs"] == "192,5120"
                      and "MatMul" in r["operator"]][-1]
        writes = [r for r in device if "IndexPutV2" in r["operator"]]
        host = [r for r in group if r["operator"] == "aten::index_put_"]
        assert len(writes) == len(host) == (5 if policy == "vl" else 0)
        elapsed = int(device[-1]["end_ns"]) - int(projection["end_ns"])
        print(f"{policy:10} projection end to image write end {elapsed / 1e3:.3f} us")
        for r in writes:
            print("  IndexPutV2", r["inputs"].split(";")[1], "into", r["outputs"])


if __name__ == "__main__":
    with CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(sys.argv) > 1:
        live = [list(map(str, row)) for p in POLICIES
                for row in extract(Path(sys.argv[1]), p)]
        assert live == [list(row.values()) for row in rows]
        print(f"Matched all {len(live)} rows against the three original databases.")
    report(rows)
