"""Replay 18 exact matrix windows with explicit round-robin DP rank selection."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import Bench, request

CASES = (("photo", 1), ("photo", 3), ("hd", 3))


def pinned(engine, row, rank):
    q, item = request(
        engine, row["family"], row["images"], row["target"], row["serial"], rank
    )
    assert item["digest"] == row["digest"]
    body = json.loads(q.data)
    body["cache_salt"] = hashlib.sha256(
        f"explicit-{row['serial']}".encode()
    ).hexdigest()
    return Request(q.full_url, json.dumps(body).encode(), q.headers), item


def replay(engine, directory):
    with (directory / "matrix.jsonl").open() as src:
        windows = [json.loads(line) for line in src]
    assert len(windows) == 222 and engine in ("sg", "v")
    selected = []
    for run in windows:
        x = run["rows"][0]
        if (
            (x["family"], x["images"]) in CASES
            and x["target"] == 1024
            and run["c"] in (4, 8)
        ):
            selected.append(run)
    assert len(selected) == 18
    with (directory / "balanced.jsonl").open("x") as log, ThreadPoolExecutor(8) as pool:
        bench = Bench(engine, log, pool)
        for i, (kind, count) in enumerate(CASES):
            warm = [
                request(engine, kind, count, 32, 20000 + 8 * i + j, j % 4)
                for j in range(8)
            ]
            bench.window("burn", 0, 8, warm)
        for run in selected:
            reqs = [pinned(engine, row, i % 4) for i, row in enumerate(run["rows"])]
            bench.window("explicit", run["trial"], run["c"], reqs)
    print("BALANCED_OK")


if __name__ == "__main__":
    replay(sys.argv[1], Path("/out"))
