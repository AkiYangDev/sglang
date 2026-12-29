"""Union of selected intervals; not a device utilization metric."""

import csv
import io
import json
import sys
import zipfile
from decimal import Decimal as D

root = "vision-profile/vision_ascend_pt/ASCEND_PROFILER_OUTPUT/"
with zipfile.ZipFile(sys.argv[1]) as z:
    marks = json.loads(z.read(root + "trace_view.json"), parse_float=D)
    with z.open(root + "kernel_details.csv") as f:
        records = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
for m in sorted(
    (x for x in marks if x["name"].startswith("native_")), key=lambda x: x["name"]
):
    rows = []
    for r in records:
        a = D(r["Start Time(us)"]) - D(m["ts"])
        b = a + D(r["Duration(us)"])
        if 0 <= a < m["dur"]:
            assert b <= m["dur"]
            rows.append((a, b, r["Stream ID"], r["Type"]))
    rows.sort()
    union = last = D(0)
    for a, b, _, _ in rows:
        union += max(D(0), b - max(a, last))
        last = max(b, last)
    total = sum(b - a for a, b, _, _ in rows)
    print(
        m["name"],
        len(rows),
        "span",
        m["dur"],
        "sum",
        round(total, 3),
        "union",
        round(union, 3),
        "uncovered",
        round(m["dur"] - union, 3),
    )
    if m["name"] == "native_0_0":
        q = next(x for x in rows if x[-1] == "FusedInferAttentionScore")
        for a, b, st, op in rows:
            if a < q[1] and q[0] < b:
                print(
                    st,
                    op,
                    round(a, 3),
                    round(b, 3),
                    "intersection",
                    round(min(b, q[1]) - max(a, q[0]), 3),
                )
        print("first", rows[0][0], "last", round(last, 3))

        # The streams in this extract do not account for the entire device.
        lead = rows[0][0]
        inner = last - lead - union
        tail = m["dur"] - last
        assert abs(lead + inner + tail - (m["dur"] - union)) < D("0.00001")
        print(
            "uncovered us before/between/after",
            round(lead, 3),
            round(inner, 3),
            round(tail, 3),
        )
