"""Run the same 16-request batch on each revision, then profile separately."""

import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import requests

backend = sys.argv[1]
url = "http://127.0.0.1:30168"


def run(seed, length):
    rng = random.Random(seed)
    inputs = [rng.choices(range(1000, 20000), k=256) for _ in range(16)]
    t = time.perf_counter()
    r = requests.post(
        url + "/generate",
        json=dict(
            input_ids=inputs,
            sampling_params=dict(temperature=0, max_new_tokens=length, ignore_eos=True),
            stream=False,
        ),
        timeout=900,
    )
    if not r.ok:
        print(r.text[:500])
        r.raise_for_status()
    data = r.json()
    elapsed = time.perf_counter() - t
    assert len(data) == 16
    for item in data:
        meta = item["meta_info"]
        assert meta["prompt_tokens"] == 256 and meta["completion_tokens"] == length, (
            meta
        )
    print(
        seed,
        "seconds",
        round(elapsed, 4),
        "output tok/s",
        round(16 * length / elapsed, 2),
        "cached",
        sum(item["meta_info"]["cached_tokens"] for item in data),
        flush=True,
    )
    return elapsed, data


if len(sys.argv) > 2 and sys.argv[2] == "profile":
    key = os.environ["SGLANG_ADMIN_API_KEY"]
    r = requests.post(
        url + "/start_profile",
        headers={"Authorization": "Bearer " + key},
        json=dict(
            output_dir=str(Path("prof-" + backend).resolve()),
            num_steps=10,
            profile_by_stage=True,
            with_stack=False,
            record_shapes=False,
        ),
        timeout=180,
    )
    print(r.status_code, r.text[:120], flush=True)
    r.raise_for_status()
    run(912, 64)
else:
    run(899, 32)
    results = [run(seed, 128) for seed in range(900, 903)]
    Path(backend + ".json").write_text(json.dumps(results))
    print("median output tok/s", 2048 / statistics.median(t for t, _ in results))
