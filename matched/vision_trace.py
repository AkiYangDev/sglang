"""Inspect each active DP worker. Durations are in milliseconds."""

import json
import sqlite3
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def report(tag, directory):
    archive = Path(__file__).parent / f"{tag}-r0.zip"
    with zipfile.ZipFile(archive) as z:
        db = next(name for name in z.namelist() if name.endswith(".db"))
        f = Path(z.extract(db, path=directory))
    with closing(sqlite3.connect(f.as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute("""
            SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER), s.value
            FROM TASK t
            JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId
            JOIN STRING_IDS s ON c.name = s.id
            ORDER BY CAST(t.startNs AS INTEGER)
        """).fetchall()
        intervals = [
            (a, b) for a, b, name in rows if name == "FusedInferAttentionScore"
        ]
        assert len(intervals) == 32
        begin, end = intervals[0][0], intervals[-1][1]
        total = sum(b - a for a, b in intervals)
        tasks = [
            (max(a, begin), min(b, end), name)
            for a, b, name in rows
            if b > begin and a < end
        ]
        frontier, covered = begin, 0
        for a, b, _ in tasks:
            covered += max(0, b - max(a, frontier))
            frontier = max(frontier, b)
        return {
            "compute_tasks": len(tasks),
            "compute_union_ms": covered / 1e6,
            "uncovered_ms": (end - begin - covered) / 1e6,
            "operators": Counter(row[2] for row in tasks),
            "worker_db": f.name,
            "fia_count": len(intervals),
            "first_fia_start_ns": begin,
            "last_fia_end_ns": end,
            "first_to_last_fia_ms": (end - begin) / 1e6,
            "fia_sum_ms": total / 1e6,
            "between_fia_ms": (end - begin - total) / 1e6,
        }


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(
            json.dumps(
                {key: report(key, directory) for key in ("sg-default", "sg", "vl")},
                indent=2,
            )
        )
