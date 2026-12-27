"""Four-rank DS1214. Separate sustained closed-loop, synchronized waves and routing."""

import argparse
import base64
import hashlib
import io
import itertools
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from measure import send, make

CLOCK = time.perf_counter
FAMILIES = {
    "photo": ("cat.jpeg", "dog.jpeg"),
    "doc": ("graph-batch.png",),
    "hd": ("sg-fia.png",),
}
CASES = list(itertools.product(FAMILIES, (1, 3), (128, 512, 1024), (1, 2, 4, 8)))
CHAT = "http://127.0.0.1:30361/v1/chat/completions"
ASK = "Describe each image in order and transcribe any visible text. Give as much detail as you can."
IMAGES = {}


def fixture(family, index, serial):
    sources = FAMILIES[family]
    name = sources[index % len(sources)]
    if name not in IMAGES:
        with Image.open(ROOT / name) as src:
            IMAGES[name] = src.convert("RGB")
    # Each measured input has a different marker. Keep dimensions and file type.
    rgb = IMAGES[name].copy()
    rgb.paste((serial & 255, serial >> 8 & 255, 127), (0, 0, 16, 16))
    buf = io.BytesIO()
    fmt = "jpeg" if name.endswith(".jpeg") else "png"
    rgb.save(buf, format=fmt, quality=92, compress_level=2)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/{fmt};base64," + encoded},
    }


def request(engine, family, count, length, serial, rank):
    if family == "control":
        body = json.loads(make("one" if count == 1 else "three", serial, length).data)
        del body["thinking"]
    else:
        content = [fixture(family, j, serial * 3 + j) for j in range(count)]
        content.append({"type": "text", "text": ASK})
        body = dict(
            model="dsv41-1214",
            messages=[dict(role="user", content=content)],
            temperature=0,
            max_tokens=length,
            ignore_eos=True,
            stream=True,
            stream_options={"include_usage": True},
        )
    digest = hashlib.sha256(json.dumps(body["messages"]).encode()).hexdigest()
    body["cache_salt"] = hashlib.sha256(f"fm4-r2-{serial}".encode()).hexdigest()
    headers = {"Content-Type": "application/json"}
    if engine == "sg":
        body["thinking"] = {"type": "disabled"}
        if rank is not None:
            body["routed_dp_rank"] = rank
    else:
        body["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
        if rank is not None:
            headers["X-data-parallel-rank"] = str(rank)
    return Request(CHAT, json.dumps(body).encode(), headers), dict(
        digest=digest,
        serial=serial,
        rank=rank,
        target=length,
        family=family,
        images=count,
    )


def execute(pair, barrier=None):
    req, info = pair
    if barrier:
        barrier.wait(timeout=30)
    info["start"] = time.time()
    try:
        info.update(send(req))
    except Exception as e:
        info["error"] = type(e).__name__
    info["end"] = time.time()
    info["ok"] = info.get("finish") == "length" and info["target"] == info.get("output")
    return info


def record(log, phase, trial, c, start, seconds, rows):
    row = dict(phase=phase, trial=trial, c=c, start=start, seconds=seconds, rows=rows)
    print(json.dumps(row, separators=(",", ":")), file=log, flush=True)
    assert all(x["ok"] for x in rows), [
        (x["serial"], x.get("error"), x.get("finish")) for x in rows if not x["ok"]
    ]
    assert all(x["cached"] == 0 for x in rows), "prefix hit"
    if phase != "steady":
        x = rows[0]
        print(
            f"{phase:<8} {trial:>2} {x['family']:<8} {x['images']:>2} {x['target']:>4} "
            f"{c:>2} {len(rows):>3} {x['prompt']:>5} {statistics.median(r['ttft_ms'] for r in rows):>7.1f} "
            f"{statistics.median(r['tpot_ms'] for r in rows):>6.2f} "
            f"{sum(r['output'] for r in rows) / seconds:>7.2f}",
            flush=True,
        )


class Bench:
    def __init__(self, engine, log, pool):
        self.engine, self.log, self.pool = engine, log, pool
        self.serial = itertools.count(1000)

    def prepare(self, case, n=None, pin=False):
        family, count, length, c = case
        return [
            request(
                self.engine,
                family,
                count,
                length,
                next(self.serial),
                i % 4 if pin else None,
            )
            for i in range(n or c)
        ]

    def window(self, phase, trial, c, reqs):
        barrier = threading.Barrier(c)

        def run(i):
            return execute(reqs[i], barrier if i < c else None)

        stamp = time.time()
        start = CLOCK()
        rows = list(self.pool.map(run, range(len(reqs)))) if len(reqs) == c else None
        if rows is None:
            with ThreadPoolExecutor(c) as workers:
                rows = list(workers.map(run, range(len(reqs))))
        record(self.log, phase, trial, c, stamp, CLOCK() - start, rows)

    def route(self):
        for count, c in itertools.product((1, 3), (4, 8)):
            for trial in range(3):
                for pin in (False, True) if trial % 2 == 0 else (True, False):
                    case = "control", count, 32, c
                    self.window("burn", trial, c, self.prepare(case, c, pin))
                    self.window(
                        "pinned" if pin else "auto",
                        trial,
                        c,
                        self.prepare(case, 24 if c == 4 else 32, pin),
                    )

    def matrix(self):
        for family, count in itertools.product(FAMILIES, (1, 3)):
            self.window("burn", 0, 4, self.prepare((family, count, 32, 4), pin=True))
        rng = random.Random(1214)
        todo = []
        for trial in range(3):
            cases = CASES.copy()
            rng.shuffle(cases)
            todo.extend((trial, case) for case in cases)
        # Keep picture encoding outside timed requests. Overlap it with the preceding wave.
        with ThreadPoolExecutor(1) as producer:
            batch = producer.submit(self.prepare, todo[0][1])
            for i, (trial, case) in enumerate(todo):
                requests = batch.result()
                if i + 1 < len(todo):
                    batch = producer.submit(self.prepare, todo[i + 1][1])
                self.window("matrix", trial, case[-1], requests)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("sg", "v"))
    parser.add_argument("phase", choices=("route", "matrix"))
    opt = parser.parse_args()
    print("phase    R  kind     img  out  C   N prompt TTFT50 TPOT50   tok/s")
    with (
        Path("/out", opt.phase + ".jsonl").open("x") as log,
        ThreadPoolExecutor(8) as pool,
    ):
        bench = Bench(opt.engine, log, pool)
        getattr(bench, opt.phase)()
    print("COMPLETE", opt.phase)


if __name__ == "__main__":
    main()
