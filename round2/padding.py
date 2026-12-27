"""Match the 573/574 controls at one common ViT input resolution."""

import base64
import collections
import hashlib
import io
import itertools
import json
import secrets
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

PROMPT = "List the colors of the images from first to last. Use only RED, BLUE or YELLOW, separated by commas. Include repeated colors. No other words."
COLORS = ("YELLOW", "BLUE", "RED")
URL = "http://127.0.0.1:30361/v1/chat/completions"


def fixture(color, case):
    if case in ("573", "574"):
        data = Path(f"{color.lower()}-{case}.png").read_bytes()
    else:
        image = Image.new("RGB", (644, 476), color.lower())
        if case != "full":
            x = {"right": 643, "left": 0}[case]
            image.paste((127, 127, 127), (x, 0, x + 1, 476))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        data = stream.getvalue()
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(data).decode()
        },
    }


def submit(engine, case, order, photos):
    content = [photos[c] for c in order] + [{"type": "text", "text": PROMPT}]
    payload = dict(
        model="dsv41-1214",
        temperature=0,
        max_tokens=32,
        stream=False,
        messages=[dict(role="user", content=content)],
        cache_salt=secrets.token_hex(16),
    )
    headers = {"Content-Type": "application/json"}
    if engine == "sg":
        payload.update(thinking={"type": "disabled"}, routed_dp_rank=0)
    else:
        payload.update(
            chat_template_kwargs={"thinking": False, "enable_thinking": False}
        )
        headers["X-data-parallel-rank"] = "0"
    with urlopen(
        Request(URL, json.dumps(payload).encode(), headers), timeout=240
    ) as fp:
        body = json.load(fp)
    usage = body["usage"]
    answer = body["choices"][0]
    assert answer["finish_reason"] == "stop"
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    output = "".join(answer["message"]["content"].upper().split()).rstrip(".")
    return dict(
        case=case,
        expected=",".join(order),
        output=output,
        tokens=usage["prompt_tokens"],
        digest=hashlib.sha256(json.dumps(payload["messages"]).encode()).hexdigest(),
    )


def main(engine):
    assert engine in ("sg", "v")
    history = {}
    print("NPU DS1214   rank 0, no prefix hit   |  27 ordered triples")
    print("case      exact    tokens     identical vs 573 / 574")
    with Path("/out/pad.jsonl").open("x") as log:
        for case in ("573", "574", "right", "full", "left"):
            photos = {c: fixture(c, case) for c in COLORS}
            answers = {}
            tokens = set()
            for order in itertools.product(COLORS, repeat=3):
                r = submit(engine, case, order, photos)
                print(json.dumps(r), file=log, flush=True)
                answers[r["expected"]] = r["output"]
                tokens.add(r["tokens"])
            history[case] = answers
            matches = [
                sum(v == history[k].get(a) for a, v in answers.items())
                if k in history
                else "-"
                for k in ("573", "574")
            ]
            print(
                f"{case:<9} {sum(a == v for a, v in answers.items()):2}/27    "
                f"{str(sorted(tokens)):<12} {matches[0]:>2} / {matches[1]:>2}",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
