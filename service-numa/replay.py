"""Repeat the serial image workload on a dedicated local SGLang server.

This flushes the server caches before every request. Run only on a test instance.
"""

import argparse
import base64
import itertools
import json
import os
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

SERVER = "http://127.0.0.1:30124"
CAT = ("CAT",)
WARMUP = [
    (),
    CAT,
    ("CAT", "DOG", "CAT"),
    ("DOG", "CAT", "DOG"),
    CAT,
    ("CAT", "CAT", "DOG"),
]


def schedule(extra):
    rng = random.Random(41)
    yield from WARMUP
    yield from [CAT] * extra
    for _ in range(4):
        orders = (
            list(itertools.product(("CAT", "DOG"), repeat=3)) + [CAT] * 8 + [()] * 2
        )
        rng.shuffle(orders)
        yield from orders


def photo(path):
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def payload(model, photos, order, rank=0):
    if not order:
        prompt = "Return only the result of 7+8."
    elif len(order) == 1:
        prompt = "Identify this animal. Use only CAT or DOG. No other words."
    else:
        prompt = (
            "Identify the animal in each of the three images from first to last. "
            "Use only CAT or DOG, separated by commas. Include repeated animals. No other words."
        )
    content = [photos[item] for item in order] + [{"type": "text", "text": prompt}]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "stream": True,
        "max_tokens": 32,
        "ignore_eos": False,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "routed_dp_rank": rank,
    }


def measure(body):
    req = Request(
        SERVER + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    fragments = []
    first = finish = usage = None
    start = time.perf_counter()
    with urlopen(req, timeout=1200) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                text = choice.get("delta", {}).get("content")
                if text:
                    if first is None:
                        first = time.perf_counter()
                    fragments.append(text)
        else:
            raise RuntimeError("Missing stream terminator")
    end = time.perf_counter()
    if (
        first is None
        or finish != "stop"
        or usage["prompt_tokens_details"]["cached_tokens"]
    ):
        raise RuntimeError("Check stream output and cache state")
    return {
        "answer": "".join(fragments),
        "usage": usage,
        "ttft_ms": (first - start) * 1000,
        "e2e_ms": (end - start) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "images", type=Path, help="Directory containing cat.jpeg and dog.jpeg"
    )
    parser.add_argument("--extra-singles", type=int, default=0)
    parser.add_argument(
        "--control", action="store_true", help="Replay 18 requests on DP rank 1"
    )
    args = parser.parse_args()
    if args.control and args.extra_singles:
        parser.error("Control uses the original six warmups")
    photos = {
        tag: photo(args.images / (tag.lower() + ".jpeg")) for tag in ("CAT", "DOG")
    }
    flush = Request(
        SERVER + "/flush_cache?timeout=30",
        method="POST",
        headers={"Authorization": "Bearer " + os.environ["SGLANG_ADMIN_API_KEY"]},
    )
    with urlopen(SERVER + "/v1/models", timeout=15) as response:
        model = json.load(response)["data"][0]["id"]
    for i, order in enumerate(schedule(args.extra_singles)):
        if args.control and i == 18:
            break
        with urlopen(flush, timeout=50) as response:
            if response.status != 200:
                raise RuntimeError("Cache flush failed")
        row = measure(payload(model, photos, order, rank=int(args.control)))
        row.update(
            index=i,
            warm=i < len(WARMUP) + args.extra_singles,
            expected=",".join(order) or "15",
        )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
