"""Extract per-request counters from the original torch_npu Level 1 database."""

import csv
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def read_trace(root, tag):
    (db,) = (root / tag).rglob("ascend_pytorch_profiler.db")
    c = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    spans = dict()
    for label, a, b in c.execute(
        "SELECT value, CAST(startNs AS INTEGER), CAST(endNs AS INTEGER) FROM PYTORCH_API JOIN STRING_IDS ON name=id"
    ):
        if label.startswith(tag + "_") or label in (
            "JPEG_to_host_inputs",
            "upload_ViT_aligner_span",
        ):
            spans.setdefault(label, []).append((a, b))
    kernels = list(
        c.execute("""SELECT t.startNs,t.endNs,s.value,n.value
        FROM TASK t JOIN COMPUTE_TASK_INFO k USING(globalTaskId)
        JOIN STRING_IDS s ON k.opType=s.id JOIN STRING_IDS n ON k.name=n.id
        ORDER BY t.startNs""")
    )
    launches = list(
        c.execute("""SELECT startNs,endNs FROM CANN_API JOIN STRING_IDS ON name=id
         WHERE value='aclrtLaunchKernelWithHostArgs'""")
    )
    c.close()
    count = 0
    for case in ["single", "pair", "large"]:
        ((a, b),) = spans[tag + "_" + case]

        def within(events):
            return [e for e in events if a <= e[0] <= e[1] <= b]

        def duration(label):
            ((s, e),) = within(spans[label])
            return (e - s) / 1e6

        group = within(kernels)
        count += len(group)
        counts = Counter()
        total = Counter()
        for s, e, op, name in group:
            counts[op, name] += 1
            total[op, name] += e - s
        yield (
            [
                tag,
                case,
                round((b - a) / 1e6, 6),
                duration("JPEG_to_host_inputs"),
                duration("upload_ViT_aligner_span"),
                len(group),
                len(within(launches)),
                sum(total.values()) / 1e6,
            ],
            [
                [tag, case, op, name, n, total[op, name] / 1000]
                for (op, name), n in counts.items()
            ],
        )
    assert count == len(kernels), (tag, count, len(kernels))


def main(root, tags):
    with (
        open("ranges.csv", "w", newline="") as f,
        open("operators.csv", "w", newline="") as g,
    ):
        spans, ops = csv.writer(f), csv.writer(g)
        spans.writerow(
            [
                "run",
                "case",
                "marked_ms",
                "host_ms",
                "encode_ms",
                "compute_tasks",
                "aclrtLaunchKernelWithHostArgs",
                "sum_compute_ms",
            ]
        )
        ops.writerow(["run", "case", "op_type", "kernel", "count", "sum_us"])
        for tag in tags:
            for row, details in read_trace(root, tag):
                spans.writerow(row)
                ops.writerows(details)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2:])
