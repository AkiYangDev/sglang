import concurrent.futures
import gzip
import hashlib
import json
import pathlib
import re
import sys
import time
from decimal import Decimal

import requests

name = sys.argv[1]
raw = gzip.open("gsm8k.jsonl.gz", "rb").read()
assert (
    hashlib.sha256(raw).hexdigest()
    == "f3fff0327e912b3a63ce8bcbd4a4a6c39b4dee30851171d7a8ce288c6f2ffb2a"
)
data = [json.loads(l)["conversations"] for l in raw.splitlines()]
assert len(data) == 1000


def num(text):
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return str(Decimal(nums[-1]).normalize()) if nums else None


def ask(i):
    prompt, ref = data[i]
    assert prompt["from"] == "human" and ref["from"] == "gpt"
    gold = num(ref["value"].split("####")[-1])
    assert gold is not None
    rsp = requests.post(
        "http://127.0.0.1:30168/generate",
        json=dict(
            text=prompt["value"],
            sampling_params=dict(
                temperature=0,
                max_new_tokens=512,
                stop=["<｜end▁of▁sentence｜>", "<｜User｜>", "\nQuestion:"],
            ),
        ),
        timeout=600,
    )
    rsp.raise_for_status()
    d = rsp.json()
    text = d["text"]
    ans = num(text)
    return dict(
        i=i,
        ref=gold,
        ans=ans,
        ok=gold == ans,
        text=text,
        n=d["meta_info"]["completion_tokens"],
    )


start = time.monotonic()
out = pathlib.Path(name + ".gsm.jsonl")
done = (
    {row["i"]: row for row in map(json.loads, out.read_text().splitlines())}
    if out.exists()
    else {}
)
with out.open("a") as f, concurrent.futures.ThreadPoolExecutor(16) as pool:
    futures = [pool.submit(ask, i) for i in range(len(data)) if i not in done]
    for a in concurrent.futures.as_completed(futures):
        row = a.result()
        print(json.dumps(row), file=f, flush=True)
        done[row["i"]] = row
        if len(done) % 50 == 0 or len(done) in [1, 16]:
            print(
                len(done),
                sum(r["ok"] for r in done.values()),
                sum(r["n"] == 512 for r in done.values()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
