"""Read relative timestamps for the published 950DT sg-r0.zip trace."""

import argparse
import csv
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("events.csv")
COLUMNS = ("track", "task", "name", "start_ns", "end_ns", "inputs",
           "outputs", "input_types", "output_types")


def extract(db):
    # Task numbers refer to this capture only. TASK is on the device timeline.
    tasks = db.execute("""
        SELECT t.globalTaskId, name.value, t.startNs, t.endNs,
               ins.value, outs.value, it.value, ot.value
          FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
          JOIN STRING_IDS name ON name.id=c.name
          JOIN STRING_IDS ins ON ins.id=c.inputShapes
          JOIN STRING_IDS outs ON outs.id=c.outputShapes
          JOIN STRING_IDS it ON it.id=c.inputDataTypes
          JOIN STRING_IDS ot ON ot.id=c.outputDataTypes
         WHERE t.streamId=57 AND t.globalTaskId BETWEEN 227 AND 264
         ORDER BY t.startNs
    """).fetchall()
    if [r[0] for r in tasks] != list(range(227, 265)):
        raise ValueError("Expected the 38 tasks in the published clip")
    zero = int(tasks[0][2])
    if "424,574,3" not in tasks[0][4] or "1564,588" not in tasks[-1][4]:
        raise ValueError("Unexpected image or projection shape")
    rows = [["device", str(k), name, str(int(a)-zero), str(int(b)-zero),
             *(s.strip('"') for s in attrs)] for k, name, a, b, *attrs in tasks]
    # Host APIs are nested. This window identifies the preceding call, not
    # a DMA event. Never derive link bandwidth by dividing bytes by its time.
    host = []
    for table, names in [("PYTORCH_API", ("aten::to", "aten::copy_")),
                         ("CANN_API", ("aclrtSynchronizeStream", "aclrtMemcpy"))]:
        for name in names:
            record, = db.execute(f"""
                SELECT CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER), p.globalTid
                FROM {table} p JOIN STRING_IDS n ON p.name=n.id
                WHERE n.value=? AND CAST(p.startNs AS INTEGER) BETWEEN ? AND ?
            """, (name, zero-900000, zero-100000))
            host.append((name, *record))
    if len({tid for _, _, _, tid in host}) != 1:
        raise ValueError("Different host threads")
    for name, a, b, _ in host:
        rows.append(["host", "", name, str(a-zero), str(b-zero), "", "", "", ""])
    return rows


def report(rows):
    dev = {int(k): (int(a), int(b)) for t, k, _, a, b, *_ in rows if t == "device"}
    print("CPU API                      begin      end   elapsed (us)")
    for t, _, name, a, b, *_ in rows:
        if t == "host":
            print(f"{name:25} {int(a)/1000:8.3f} {int(b)/1000:8.3f} "
                  f"{(int(b)-int(a))/1000:8.3f}")
    print("NPU tasks                task sum     span    gaps (us)")
    for first, last in [(227, 242), (243, 258), (259, 259), (260, 263), (227, 263)]:
        work = sum(dev[i][1]-dev[i][0] for i in range(first, last+1))
        span = dev[last][1]-dev[first][0]
        print(f"{first}-{last}                   {work/1000:7.3f}  "
              f"{span/1000:7.3f} {(span-work)/1000:7.3f}")
    print(f"projection starts at {dev[264][0]/1000:.3f} us")


def bench():
    with DATA.with_name("latency.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    print("Standalone P50 (ms)   prepare   encode+sync   total")
    for size in ("574x424", "2400x1700"):
        subset = [r for r in rows if r["size"] == size]
        if len(subset) != 40:
            raise ValueError(f"Missing calls for {size}")
        p, e, t = (median(int(r[k]) for r in subset)/1e6
                   for k in ("prepare_ns", "encode_sync_ns", "total_ns"))
        print(f"{size:18}  {p:8.3f}    {e:8.3f}  {t:8.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="sg-r0.zip")
    args = parser.parse_args()
    with DATA.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != COLUMNS:
            raise ValueError("Bad CSV header")
        rows = list(reader)
    if args.verify:
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.verify) as z:
            path = Path(z.extract("sgeq/ascend_pytorch_profiler_0.db", tmp))
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
                if extract(db) != rows:
                    raise ValueError("Profiler events differ from events.csv")
        print("DB matches events.csv")
    report(rows)
    bench()
