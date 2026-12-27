"""Sustained closed-loop traffic, no profiling in this window."""

import itertools
import json
from pathlib import Path
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import execute, request, FAMILIES


def main(engine, duration, concurrency):
    pending = queue.Queue(maxsize=concurrency * 2)
    deadline = threading.Event()
    gate = threading.Barrier(concurrency + 1)
    lock = threading.Lock()
    totals = dict(ok=0, failures=0, output=0, prefix=0)
    types = list(itertools.product(FAMILIES, (1, 3)))
    lengths = (128, 512, 1024, 128, 512, 128, 512)

    def produce():
        for i in itertools.count():
            if deadline.is_set():
                return
            kind, n = types[i % len(types)]
            data = request(engine, kind, n, lengths[i % len(lengths)], 5000 + i, None)
            while not deadline.is_set():
                try:
                    pending.put(data, timeout=1)
                    break
                except queue.Full:
                    continue

    def loop(index):
        gate.wait()
        while time.perf_counter() < until and not deadline.is_set():
            try:
                work = pending.get(timeout=20)
            except queue.Empty:
                raise RuntimeError("input queue stalled")
            if time.perf_counter() >= until:
                break
            row = execute(work)
            row["client"] = index
            with lock:
                print(json.dumps(row), file=out, flush=True)
                totals["ok"] += int(row["ok"])
                totals["failures"] += int(not row["ok"])
                totals["output"] += row.get("output", 0)
                totals["prefix"] += row.get("cached", 0)
                if not row["ok"] or totals["prefix"]:
                    deadline.set()

    generator = threading.Thread(target=produce, daemon=True)
    generator.start()
    while pending.qsize() < concurrency:
        assert generator.is_alive()
        time.sleep(0.1)
    print("steady C", concurrency, "request admission (s)", duration, flush=True)
    with (
        Path("/out/steady.jsonl").open("x") as out,
        ThreadPoolExecutor(concurrency) as pool,
    ):
        futures = [pool.submit(loop, i) for i in range(concurrency)]
        start = time.perf_counter()
        until = start + duration
        stamp = time.time()
        gate.wait()
        while not all(f.done() for f in futures):
            for f in futures:
                if f.done():
                    f.result()
            if deadline.is_set():
                break
            remaining = until - time.perf_counter()
            if remaining <= 0:
                break
            deadline.wait(min(60, remaining))
            with lock:
                elapsed = time.perf_counter() - start
                print(
                    f"{elapsed:7.1f}s completed={totals['ok']} failures={totals['failures']} "
                    f"output={totals['output']} cached={totals['prefix']}",
                    flush=True,
                )
        for f in futures:
            f.result()
        deadline.set()
        totals.update(
            start=stamp,
            seconds=time.perf_counter() - start,
            duration=duration,
            concurrency=concurrency,
        )
        Path("/out/steady.json").write_text(json.dumps(totals))
        print(totals, flush=True)
        assert (
            not totals["failures"]
            and not totals["prefix"]
            and totals["seconds"] >= duration
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
