"""Matched pinned waves. Preserve the request bytes from the earlier matrix."""

import sys, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/work")
from load import Bench, request
from balanced import pinned
from match import profile

tag = sys.argv[1]
root = Path("/out")
with (root / (tag + ".jsonl")).open("x") as f, ThreadPoolExecutor(8) as pool:
    bench = Bench("sg", f, pool)
    for i, (family, count) in enumerate([("photo", 1), ("photo", 3), ("hd", 3)]):
        bench.window(
            "burn",
            0,
            8,
            [
                request("sg", family, count, 32, 20000 + i * 8 + j, j % 4)
                for j in range(8)
            ],
        )
    for line in (root / "matrix.jsonl").read_text().splitlines():
        run = json.loads(line)
        r = run["rows"][0]
        if (
            (r["family"], r["images"]) not in (("photo", 1), ("photo", 3), ("hd", 3))
            or r["target"] != 1024
            or run["c"] not in (1, 4, 8)
        ):
            continue
        reqs = []
        for i, row in enumerate(run["rows"]):
            q, info = pinned("sg", row, i % 4)
            body = json.loads(q.data)
            body["max_tokens"] = info["target"] = 256
            q.data = json.dumps(body).encode()
            reqs.append((q, info))
        bench.window("explicit", run["trial"], run["c"], reqs)
print("TRIAL_OK")
if tag != "device":
    profile(tag, "three")
    print("PROFILE_OK")
