"""One batch of 16 independent prompts per request, matching the Dec 26 PR measurements."""

import hashlib
import json
import random
import time
from pathlib import Path

import requests


def batch(size, length, seed):
    rng = random.Random(seed)
    inputs = [rng.choices(range(1000, 20000), k=size) for _ in range(16)]
    fingerprint = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    start = time.perf_counter()
    reply = requests.post(
        "http://127.0.0.1:30168/generate",
        json={
            "input_ids": inputs,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": length,
                "ignore_eos": True,
            },
            "stream": False,
        },
        timeout=600,
    )
    reply.raise_for_status()
    data = reply.json()
    elapsed = time.perf_counter() - start
    assert len(data) == 16
    for r in data:
        m = r["meta_info"]
        assert (
            m["prompt_tokens"],
            m["completion_tokens"],
            m["cached_tokens"],
            len(r["output_ids"]),
        ) == (size, length, 0, length), m
        assert m["finish_reason"]["type"] == "length" and not m.get(
            "num_retractions", 0
        ), m
    tokens = 16 * (size if length == 1 else length)
    print(
        f"{size}/{length} {seed} {elapsed:.6f} s {tokens / elapsed:.3f} tok/s",
        flush=True,
    )
    return {"seed": seed, "input_sha256": fingerprint, "seconds": elapsed, "rows": data}
