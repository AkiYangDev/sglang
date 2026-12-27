"""Report the first local image prefill and the following scheduler result per rank."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

QUERY = """
SELECT s.value, CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER)
FROM PYTORCH_API t JOIN STRING_IDS s ON t.name=s.id
WHERE s.value LIKE 'step[%'
   OR s.value IN ('scheduler.run_batch','scheduler.process_batch_result','copy_result_to_cpu')
ORDER BY CAST(t.startNs AS INTEGER)
"""


def measure(db):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        events = list(con.execute(QUERY))
        fia = con.execute("""
            SELECT count(*) FROM COMPUTE_TASK_INFO c
            JOIN STRING_IDS s ON c.name=s.id
            WHERE s.value='FusedInferAttentionScore'
        """).fetchone()[0]
    detail = {
        "fia": fia,
        "steps": [name for name, a, b in events if name.startswith("step[")],
    }
    step = next(
        ((a, b) for name, a, b in events if name.startswith("step[EXTEND")), None
    )
    if step is None:
        return detail
    start, end = step
    _, begin, finish = next(
        row
        for row in events
        if row[0] == "scheduler.run_batch" and row[1] <= start and row[2] >= end
    )
    prior = sum(name == "scheduler.run_batch" and a < begin for name, a, b in events)
    results = [
        (a, b) for name, a, b in events if name == "scheduler.process_batch_result"
    ]
    if len(results) <= prior or results[prior][0] < finish:
        return detail
    publish, done = results[prior]
    intervening = [
        name
        for name, a, b in events
        if name.startswith("step[") and finish <= a < publish
    ]
    detail.update(
        extend_start_ns=start,
        submit_ms=(finish - begin) / 1e6,
        result_start_ns=publish,
        delay_ms=(publish - finish) / 1e6,
        processing_ms=(done - publish) / 1e6,
        intervening=intervening,
    )
    return detail


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps(dict(db=Path(path).name, **measure(Path(path)))))
