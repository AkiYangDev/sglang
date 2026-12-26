"""Repeated six-permutation probe using the same image bytes and question."""

import asyncio
import hashlib
import itertools
import json
import sys
from pathlib import Path

import aiohttp
from client import checks, make_body, stream


async def probe(tag, out):
    orders = list(itertools.permutations(checks["rgb"][0]))
    async with aiohttp.ClientSession(base_url="http://127.0.0.1:30481") as session:
        with (out / f"{tag}-colors.jsonl").open("x") as f:
            for i in range(3):
                for order in orders if i != 1 else reversed(orders):
                    body = make_body(Path("."), order, checks["rgb"][1], 64, False)
                    row = await stream(session, body)
                    actual = [
                        s.strip().lower().strip(".")
                        for s in row.get("text", "").split(",")
                    ]
                    rec = dict(
                        order=order,
                        repeat=i,
                        correct=actual == list(order),
                        sha256=hashlib.sha256(body).hexdigest(),
                        response=row,
                    )
                    print(json.dumps(rec), file=f, flush=True)
                    print(i, order, row.get("text"), rec["correct"], flush=True)


if __name__ == "__main__":
    asyncio.run(probe(sys.argv[1], Path(sys.argv[2])))
