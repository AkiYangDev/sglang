"""List temporary allocations live at the baseline's highest allocation watermark."""

import sqlite3
import sys
from pathlib import Path

db = Path(sys.argv[1]).resolve()
with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
    origin = conn.execute("SELECT MIN(startNs) FROM TASK").fetchone()[0]
    peak, total = conn.execute("""
        SELECT allocationTime, allocationTotalAllocated
        FROM OP_MEMORY ORDER BY allocationTotalAllocated DESC LIMIT 1
    """).fetchone()
    print(f"peak t={(peak - origin) / 1e6:.6f} ms, allocated={total / 2**20:.4f} MiB")
    for op, size, start, end in conn.execute(
        """
        SELECT s.value, m.size, m.allocationTime, m.releaseTime
        FROM OP_MEMORY m JOIN STRING_IDS s ON s.id=m.name
        WHERE m.allocationTime<=? AND m.releaseTime>? AND m.size>=?
        ORDER BY m.allocationTime
    """,
        (peak, peak, 40 * 2**20),
    ):
        print(
            op,
            f"{size / 2**20:.3f} MiB",
            f"{(start - origin) / 1e6:.6f}..{(end - origin) / 1e6:.6f} ms",
        )
