"""Use matching per-layer boundaries and report overlap separately from wall time."""

import csv
import statistics
import sys
from collections import Counter
from pathlib import Path


def summarize(path):
    for f in Path(path).rglob("kernel_details.csv"):
        with f.open(encoding="utf-8-sig") as log:
            rows = list(csv.DictReader(log))
        if sum(row["Type"] == "FusedInferAttentionScore" for row in rows) != 32:
            continue

        def start(row):
            return float(row["Start Time(us)"])

        rows.sort(key=start)
        gates = [
            r
            for r in rows
            if r["Type"]
            in ("MoeDistributeDispatchV3", "MoeDistributeDispatchV2", "MegaMoe")
        ]
        print(path, "device", gates[-1]["Device_id"], Counter(r["Type"] for r in gates))
        # DSV4.1 has 40 decoder layers. Ignore the prefill step and the final partial window.
        decode = gates[-120:]
        for index in (0, 40):
            step = decode[index : index + 40]
            low, high = start(step[0]), start(decode[index + 40])
            stream = step[0]["Stream ID"]
            body = [
                r for r in rows if low <= start(r) < high and r["Stream ID"] == stream
            ]
            summary = Counter()
            for r in body:
                summary[r["Type"]] += min(float(r["Duration(us)"]), high - start(r))
            print(
                "interval us",
                round(high - low, 1),
                "stream",
                stream,
                "tasks",
                len(body),
                "uncovered us",
                round(high - low - sum(summary.values()), 1),
            )
            print(" ".join(f"{k}={value:.1f}" for k, value in summary.most_common(9)))
        for typ in (
            "MoeDistributeDispatchV3",
            "MoeDistributeDispatchV2",
            "GroupedMatmul",
            "SglSwigluGroupQuant",
            "MoeDistributeCombineV3",
            "MegaMoe",
        ):
            ops = [r for r in body if r["Type"] == typ]
            if ops:
                print(
                    typ,
                    len(ops),
                    round(statistics.median(float(r["Duration(us)"]) for r in ops), 2),
                    ops[0]["Input Shapes"][:110],
                    ops[0]["Input Data Types"][:115],
                )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        summarize(path)
