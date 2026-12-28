"""Follow three streamed image requests on an existing SGLang service."""
import argparse
import base64
import io
import json
import os
import time
from urllib.request import Request, urlopen

from PIL import Image


def payload(model, color):
    buf = io.BytesIO()
    Image.new("RGB", (640, 320), color).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What is the color of the image? Answer only RED or BLUE."},
    ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "max_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def trace(endpoint, body, key, verbose):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = Request(endpoint, data=json.dumps(body).encode(), headers=headers)
    answer = []
    first = finish = usage = None
    start = time.perf_counter()
    with urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if verbose:
                print(event)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if text:
                    if first is None:
                        first = round(1000 * (time.perf_counter() - start), 2)
                    answer.append(text)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        else:
            raise RuntimeError("Stream ended before [DONE]")
    return "".join(answer), first, finish, usage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--events", action="store_true", help="Print the returned JSON events")
    args = parser.parse_args()
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    for color in ("red", "blue", "red"):
        body = payload(args.model, color)
        answer, first, finish, usage = trace(
            endpoint, body, os.environ.get("SGLANG_API_KEY"), args.events
        )
        print(color, repr(answer), "first_content_ms", first, "finish", finish, "usage", usage)
