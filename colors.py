"""Offline by default. --send only contacts a loopback SGLang service."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def png(name):
    return Path(name + ".png").read_bytes()


def body(colors):
    content = []
    for name in colors:
        data = base64.b64encode(png(name)).decode()
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
        )
    content.append(
        {
            "type": "text",
            "text": "List each solid color in image order. Only output comma-separated English color names.",
        }
    )
    return json.dumps(
        {
            "model": "dsv41",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": False,
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": False,
                "thinking_mode": "chat",
            },
        }
    ).encode()


def send(data):
    req = Request(
        "http://127.0.0.1:30481/v1/chat/completions",
        data,
        {"Content-Type": "application/json"},
    )
    text, usage, finish, done = [], None, None, False
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                done = True
                break
            event = json.loads(chunk)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                text.append(choice["delta"].get("content") or "")
                finish = choice.get("finish_reason") or finish
    if not (done and usage and finish and "".join(text).strip()):
        raise RuntimeError("Incomplete stream")
    print("LIVE", "".join(text), finish, usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--single", action="store_true")
    opts = parser.parse_args()
    if opts.single:
        if opts.send:
            send(body(["red"]))
        else:
            print("single request bytes", len(body(["red"])))
    else:
        for record, colors in zip(
            json.loads(Path("color-checks.json").read_text()),
            [["red", "lime", "blue"], ["blue", "lime", "red"]],
            strict=True,
        ):
            data = body(colors)
            digest = hashlib.sha256(data).hexdigest()
            print(
                record["case"],
                digest,
                "historical bytes match",
                digest == record["sha256"],
            )
            row = record["rows"][0]
            print("ARCHIVE", row["text"], row["finish"], row["prompt"], row["output"])
            if opts.send:
                send(data)
