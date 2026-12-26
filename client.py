import json
import random
import sys
import time

import requests

url = "http://127.0.0.1:35718"
s = requests.Session()
s.trust_env = False
run = sys.argv[1] if len(sys.argv) > 1 else "a"


def request(arm, b, id):
    t = time.perf_counter_ns()
    with s.post(
        url + "/generate",
        data=b,
        headers={
            "Content-Type": "application/json",
            "x-validator": arm,
            "x-measure": id,
        },
        stream=True,
        timeout=240,
    ) as r:
        if not r.ok:
            raise RuntimeError((r.status_code, r.text[:250]))
        first = None
        for line in r.iter_lines(chunk_size=256):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                break
            stamp = time.perf_counter_ns()
            x = json.loads(line[6:])
            if "error" in x:
                raise RuntimeError(str(x["error"])[:250])
            if x["meta_info"]["completion_tokens"] and first is None:
                first = stamp
        end = time.perf_counter_ns()
    m = x["meta_info"]
    assert (
        m["completion_tokens"] == 1 and first and m["finish_reason"]["type"] == "length"
    ), m
    print(
        json.dumps(
            dict(
                id=id,
                arm=arm,
                ttft=(first - t) * 1e-6,
                e2e=(end - t) * 1e-6,
                n=m["prompt_tokens"],
                cached=m["cached_tokens"],
                tokens=x["output_ids"],
            )
        ),
        flush=True,
    )


for n in [4096, 32768, 131072]:
    rng = random.Random(410 + n)
    ids = [rng.randrange(1000, 50000) for _ in range(n)]
    b = json.dumps(
        dict(
            input_ids=ids,
            stream=True,
            sampling_params=dict(max_new_tokens=1, temperature=0.0, ignore_eos=True),
        ),
        separators=(",", ":"),
    ).encode()
    for i in range(-4, 24):
        for arm in ["main", "head"] if i % 2 == 0 else ["head", "main"]:
            request(arm, b, f"{run}_{n}_{i}_{arm}")
print("PASS")
