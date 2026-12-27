import base64
import hashlib
import itertools
import json
import secrets
import sys
from pathlib import Path
from urllib.request import Request, urlopen

PROMPT = "List the colors of the images from first to last. Use only RED, BLUE or YELLOW, separated by commas. Include repeated colors. No other words."


def image(c, size):
    data = Path(f"{c}-{size[0]}.png").read_bytes()
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(data).decode()
        },
    }


def cases():
    for w in (574, 573):
        for order in itertools.product(("YELLOW", "BLUE", "RED"), repeat=3):
            pictures = [image(c.lower(), (w, 424)) for c in order]
            yield str(w), pictures, PROMPT, ",".join(order)

    photos = {}
    for animal in ("CAT", "DOG"):
        data = Path(animal.lower() + ".jpeg").read_bytes()
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        photos[animal] = {"type": "image_url", "image_url": {"url": url}}
    prompt = (
        "Identify the animal in each of the three images from first to last. "
        "Use only CAT or DOG, separated by commas. Include repeated animals. No other words."
    )
    for order in itertools.product(photos, repeat=3):
        yield "photo", [photos[c] for c in order], prompt, ",".join(order)


host = "http://127.0.0.1:30361"
for tag, pictures, prompt, expected in cases():
    messages = [
        {"role": "user", "content": pictures + [{"type": "text", "text": prompt}]}
    ]
    rec = {
        "tag": tag,
        "expected": expected,
        "digest": hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
    }
    if len(sys.argv) > 1:
        print(json.dumps(rec), flush=True)
        continue
    payload = {
        "messages": messages,
        "model": "dsv41-1214",
        "max_tokens": 32,
        "temperature": 0,
        "stream": False,
        "chat_template_kwargs": {"thinking":False,"enable_thinking":False},
        "cache_salt": secrets.token_hex(16),
    }
    req = Request(
        host + "/v1/chat/completions",
        json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=180) as r:
        resp = json.load(r)
    ch = resp["choices"][0]
    answer = ch["message"]["content"] or ""
    reasoning = ch["message"].get("reasoning") or ch["message"].get("reasoning_content")
    rec.update(
        answer=answer,
        usage=resp["usage"],
        reasoning=bool(reasoning),
        finish=ch["finish_reason"],
        ok="".join(answer.upper().split()).rstrip(".") == expected,
    )
    print(json.dumps(rec), flush=True)
    assert not reasoning and answer and rec["finish"] == "stop"
    assert rec["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
