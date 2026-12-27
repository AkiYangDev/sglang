"""Stream identical OpenAI requests to one local server. Times in ms."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

import aiohttp
from PIL import Image

cases = {
    "single": ["cat.jpeg"],
    "triple": ["cat.jpeg", "dog.jpeg", "cat.jpeg"],
    "large": ["large.jpeg"],
    "mixed": ["large.jpeg", "dog.jpeg", "wide.jpeg"],
}
checks = {
    "cat": (["cat.jpeg"], "Name the animal in one English word."),
    "dog": (["dog.jpeg"], "Name the animal in one English word."),
    "pair": (
        ["cat.jpeg", "dog.jpeg"],
        "Name the animals in image order. Only output comma-separated English names.",
    ),
    "reverse": (
        ["dog.jpeg", "cat.jpeg"],
        "Name the animals in image order. Only output comma-separated English names.",
    ),
    "three": (
        cases["triple"],
        "Name the animals in image order. Only output comma-separated English names.",
    ),
    "rgb": (
        ["red", "green", "blue"],
        "List each solid color in image order. Only output comma-separated English color names.",
    ),
    "bgr": (
        ["blue", "green", "red"],
        "List each solid color in image order. Only output comma-separated English color names.",
    ),
    "large": (
        cases["large"],
        "Describe the main subject of the image in one sentence.",
    ),
    "mixed": (
        cases["mixed"],
        "Briefly describe each image in order, one short phrase each.",
    ),
}
prompt = "Describe the images in order in English. Give details about each subject and its surroundings."


def make_body(directory, names, question, limit, fixed):
    content = []
    for name in names:
        if "." in name:
            raw = (directory / name).read_bytes()
            fmt = name.split(".")[-1]
        else:
            buf = io.BytesIO()
            Image.new("RGB", (384, 384), "lime" if name == "green" else name).save(
                buf, format="PNG"
            )
            raw = buf.getvalue()
            fmt = "png"
        data = base64.b64encode(raw).decode()
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/{fmt};base64,{data}"},
            }
        )
    content.append({"type": "text", "text": question})
    return json.dumps(
        {
            "model": "dsv41",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": limit,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": fixed,
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": False,
                "thinking_mode": "chat",
            },
        }
    ).encode()


async def stream(session, body):
    start = time.perf_counter()
    row = {"content_ms": []}
    parts = []
    first = last = None
    ended = False
    try:
        async with session.post(
            "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(resp.status, (await resp.text())[:500])
            async for line in resp.content:
                if not line.startswith(b"data:"):
                    continue
                now = time.perf_counter()
                line = line[5:].strip()
                if line == b"[DONE]":
                    ended = True
                    break
                result = json.loads(line)
                if "error" in result:
                    raise RuntimeError(str(result["error"])[:500])
                if usage := result.get("usage"):
                    row.update(
                        prompt=usage["prompt_tokens"],
                        output=usage["completion_tokens"],
                        cached=(usage.get("prompt_tokens_details") or {}).get(
                            "cached_tokens"
                        ),
                    )
                for choice in result.get("choices", []):
                    if stop := choice.get("finish_reason"):
                        row["finish"] = stop
                    delta = choice["delta"]
                    if delta.get("reasoning") or delta.get("reasoning_content"):
                        raise ValueError("unexpected reasoning stream")
                    if piece := delta.get("content"):
                        first = first or now
                        last = now
                        parts.append(piece)
                        row["content_ms"].append((now - start) * 1000)
        if first is None or not ended or not row.get("output"):
            raise ValueError("missing content, usage or DONE")
        row.update(
            ttft=(first - start) * 1000,
            text="".join(parts),
            tpot=(last - first) * 1000 / (row["output"] - 1)
            if row["output"] > 1
            else None,
        )
    except Exception as exc:  # noqa: BLE001 - keep individual request failures in the record
        row["error"] = repr(exc)[:550]
    row["e2e"] = (time.perf_counter() - start) * 1000
    return row


async def run(args):
    out = args.results / f"{args.tag}-{args.mode}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(
        base_url=args.base, timeout=aiohttp.ClientTimeout(total=1200), trust_env=False
    ) as session:

        async def group(key, names, question, limit, concurrency, count, stage):
            body = make_body(args.images, names, question, limit, args.mode != "check")
            rows = []

            async def worker(n):
                for _ in range(n):
                    row = await stream(session, body)
                    if (
                        args.mode != "check"
                        and not row.get("error")
                        and row["output"] != limit
                    ):
                        row["error"] = "unexpected completion length"
                    rows.append(row)

            start = time.perf_counter()
            await asyncio.gather(
                *(worker(count // concurrency) for _ in range(concurrency))
            )
            window = time.perf_counter() - start
            rec = {
                "case": key,
                "stage": stage,
                "concurrency": concurrency,
                "count": count,
                "seconds": window,
                "sha256": hashlib.sha256(body).hexdigest(),
                "rows": rows,
            }
            with out.open("a") as f:
                print(json.dumps(rec, ensure_ascii=False), file=f)
            errors = [r for r in rows if "error" in r]
            print(
                key,
                stage,
                concurrency,
                count,
                round(window, 3),
                len(errors),
                errors[:1] or rows[:1],
                flush=True,
            )
            if len(errors) == len(rows):
                raise RuntimeError(key)

        async def control(path):
            payload = {}
            if path == "start_profile" and args.tag.startswith("sg"):
                payload = {
                    "output_dir": f"/out/{args.tag}-profile",
                    "with_stack": False,
                    "record_shapes": False,
                }
            key = (
                os.getenv("SGLANG_ADMIN_API_KEY") if args.tag.startswith("sg") else None
            )
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            async with session.post("/" + path, json=payload, headers=headers) as r:
                print(path, r.status, (await r.text())[:300], flush=True)
                r.raise_for_status()

        if out.exists():
            raise FileExistsError(out)
        if args.mode == "check":
            for key, (names, q) in checks.items():
                await group(key, names, q, 64, 1, 1, "answer")
        elif args.mode == "profile":
            await group("single", cases["single"], prompt, 2, 8, 8, "warm")
            await control("start_profile")
            try:
                await group("single", cases["single"], prompt, 2, 8, 8, "trace")
            finally:
                await control("stop_profile")
        elif args.mode == "repeat":
            for key, names in reversed(list(cases.items())):
                await group(key, names, prompt, 16, 8, 8, "warm")
                await group(key, names, prompt, 16, 8, 32, "measure")
        elif args.mode == "png":
            for key, names in [("png", ["cat.png"]), ("largepng", ["large.png"])]:
                await group(key, names, prompt, 16, 8, 8, "warm")
                await group(key, names, prompt, 16, 8, 32, "measure")
        elif args.mode == "warmup":
            for key, names in cases.items():
                await group(key, names, prompt, 16, 8, 8, "warm")
        else:
            for c, n in [(1, 20), (8, 32)]:
                for key, names in cases.items():
                    await group(key, names, prompt, 16, c, max(c, 3), "warm")
                    await group(key, names, prompt, 16, c, n, "measure")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument(
        "mode", choices=["check", "profile", "bench", "warmup", "repeat", "png"]
    )
    p.add_argument("--images", type=Path, default=Path("./images"))
    p.add_argument("--results", type=Path, default=Path("./results"))
    p.add_argument("--base", default="http://127.0.0.1:30481")
    asyncio.run(run(p.parse_args()))
