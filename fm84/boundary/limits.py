"""Short multimodal capacity tests. Reuse the exact streaming client from Issue 76."""

import base64
import io
import json
import runpy
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from PIL import Image

client = runpy.run_path("/work/measure.py")
send, admin = client["send"], client["admin"]
out = Path("/out")
cases = {
    "one": [(640, 384)],
    "three": [(640, 384)] * 3,
    "five": [(640, 384), (384, 640), (574, 424), (1211, 880), (2400, 1700)],
    "eight": [
        (640, 384),
        (384, 640),
        (573, 424),
        (574, 424),
        (1210, 880),
        (1211, 880),
        (1024, 768),
        (2400, 1700),
    ],
    "big": [(2400, 1700)] * 5,
}


def make(case, i, limit, fill):
    req = client["make"]("one", i, limit)
    body = json.loads(req.data)
    msg = body["messages"][0]
    text = msg["content"][-1]
    text["text"] += " test" * fill
    items = []
    for j, size in enumerate(cases[case]):
        buf = io.BytesIO()
        rgb = [226, (i * 7 + j * 13) % 177, (i + j) % 53]
        Image.new("RGB", size, tuple(rgb[j % 3 :] + rgb[: j % 3])).save(buf, "PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        items.append({"type": "image_url", "image_url": {"url": uri}})
    msg["content"] = items + [text]
    return Request(
        req.full_url,
        json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )


def run_one(req):
    start = time.time()
    try:
        row = send(req)
    except HTTPError as e:
        row = {"status": e.code, "error": e.read().decode(errors="replace")[:290]}
    except (OSError, RuntimeError, AssertionError) as e:
        row = {"error": str(e)[:180]}
    return dict(start=start, end=time.time(), **row)


def group(f, case, n, limit, target=0, fill=0, *, index):
    batch = [make(case, index * 10 + i, limit, fill) for i in range(n)]
    with ThreadPoolExecutor(n) as pool:
        start = time.time()
        rows = list(pool.map(run_one, batch))
        dt = time.time() - start
    good = [
        r
        for r in rows
        if r.get("finish") == "length"
        and r.get("output") == limit
        and r["cached"] == 0
        and (not target or r["prompt"] == target)
    ]
    json.dump(
        {
            "case": case,
            "c": n,
            "limit": limit,
            "target": target,
            "fill": fill,
            "seconds": dt,
            "rows": rows,
        },
        f,
    )
    f.write("\n")
    f.flush()
    print(
        f"{case:6} {n:2} {len(good)}/{n}  {rows[0].get('prompt', '-')!s:>5} {limit:5} {dt:7.2f}",
        " ".join(f"{r['ttft_ms']:.0f}" for r in rows if "ttft_ms" in r),
        flush=True,
    )
    if len(good) != n:
        print("check", next(r for r in rows if r not in good), flush=True)
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    print("case    C  pass  input   out seconds  TTFT per request (ms)", flush=True)
    with (out / (sys.argv[2] + ".jsonl")).open("x") as f:
        for index, cfg in enumerate(sys.argv[3:]):
            case, c, p, l, fill = cfg.split("/")
            if mode == "prof":
                admin(
                    "start_profile",
                    {
                        "output_dir": "/out/memprof",
                        "activities": ["CPU", "GPU"],
                        "with_stack": False,
                        "record_shapes": True,
                    },
                )
            try:
                rows = group(f, case, int(c), int(l), int(p), int(fill), index=index)
            finally:
                if mode == "prof":
                    admin("stop_profile")
            if all("error" in r and r.get("status") != 400 for r in rows):
                sys.exit(1)
