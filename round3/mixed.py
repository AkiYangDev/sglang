"""Equal-work replay of the steady workload with order and placement as independent variables."""

import hashlib
import itertools
import os
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from threading import Barrier
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import FAMILIES, execute, request

CLIENTS = 8
TYPES = tuple(itertools.product(FAMILIES, (1, 3)))
LENGTHS = (128, 512, 1024, 128, 512, 128, 512)
COUNT = 2 * len(TYPES) * len(LENGTHS)
MODES = ["cycle-auto", "shuffle-auto"]


def window(trial, mode, work, out):
    tasks = Queue()
    barrier = Barrier(CLIENTS + 1)
    order = list(range(len(work)))
    if mode.startswith("shuffle"):
        random.Random(1214 + trial).shuffle(order)
    for position, idx in enumerate(order):
        req, info = work[idx]
        body = json.loads(req.data)
        body["cache_salt"] = hashlib.sha256(
            f"replay-{trial}-{mode}-{idx}".encode()
        ).hexdigest()
        tasks.put((position, req, body, info))

    def client(worker):
        rows = []
        barrier.wait(timeout=30)
        while True:
            try:
                position, req, body, info = tasks.get_nowait()
            except Empty:
                return rows
            rank = worker % 4 if mode.endswith("fixed") else None
            if rank is not None:
                body["routed_dp_rank"] = rank
            send = Request(req.full_url, json.dumps(body).encode(), req.headers)
            row = execute(
                (send, dict(info, rank=rank, client=worker, position=position)), None
            )
            rows.append(row)
            assert row["ok"] and row["cached"] == 0, row

    with ThreadPoolExecutor(CLIENTS) as pool:
        futures = [pool.submit(client, i) for i in range(CLIENTS)]
        start = time.perf_counter()
        barrier.wait(timeout=30)
        rows = [r for f in futures for r in f.result()]
        seconds = time.perf_counter() - start
    assert len(rows) == len(order)
    rows.sort(key=lambda r: r["position"])
    print(
        json.dumps({"trial": trial, "mode": mode, "seconds": seconds, "rows": rows}),
        file=out,
        flush=True,
    )
    ttft = [r["ttft_ms"] for r in rows]
    print(
        f"{trial} {mode:14} {len(rows):3} {statistics.median(ttft):7.1f} "
        f"{statistics.quantiles(ttft, n=20, method='inclusive')[-1]:7.1f} "
        f"{sum(t > 5000 for t in ttft):4} {sum(r['output'] for r in rows) / seconds:7.2f}",
        flush=True,
    )


if __name__ == "__main__":
    name = "room-mix" if os.environ.get("TAG") == "room" else "mixed"
    with (Path("/out") / (name + ".jsonl")).open("x") as out:
        print("R mode             N  TTFT50  TTFT95 >5s  tok/s")
        warm = [
            request("sg", *TYPES[i % len(TYPES)], 32, 12000 + i, None)
            for i in range(48)
        ]
        window(0, "burn-fixed", warm, out)
        for trial in (1, 2):
            work = [
                request(
                    "sg",
                    *TYPES[i % len(TYPES)],
                    LENGTHS[i % len(LENGTHS)],
                    14000 + trial * COUNT + i,
                    None,
                )
                for i in range(COUNT)
            ]
            for mode in MODES if trial == 1 else reversed(MODES):
                window(trial, mode, work, out)
        print("MIXED_OK")
