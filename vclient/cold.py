import base64, io, json, sys, time, itertools, os
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

root = "http://127.0.0.1:30361"
mode, dp = sys.argv[1], int(sys.argv[2])


def image(c, size):
    b = io.BytesIO()
    Image.new("RGB", size, c.lower()).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


single = "What is the color of the image? Answer only RED or BLUE."
pair = "List the two colors in image order. Answer only RED,BLUE or BLUE,RED."
order = "List the colors of the images from first to last. Use only RED, BLUE or YELLOW, separated by commas. Include repeated colors. No other words."


def smoke():
    r = image("red", (640, 320))
    b = image("blue", (320, 640))
    yield "text", [], "Return only the result of 7+8.", "15"
    yield "red", [r], single, "RED"
    yield "same-size-blue", [image("blue", (640, 320))], single, "BLUE"
    yield "red-again", [r], single, "RED"
    yield "wide-tall", [r, b], pair, "RED,BLUE"
    yield "tall-wide", [b, r], pair, "BLUE,RED"
    yield "large", [image("red", (2400, 1700))], single, "RED"


def triples(w, h=424):
    colors = ["YELLOW", "BLUE", "RED"]
    pics = {c: image(c, (w, h)) for c in colors}
    for cs in itertools.product(colors, repeat=3):
        yield "order%d" % w, [pics[c] for c in cs], order, ",".join(cs)


def photos():
    data = {
        c: "data:image/jpeg;base64,"
        + base64.b64encode(open(c + ".jpeg", "rb").read()).decode()
        for c in ["cat", "dog"]
    }
    for cs in itertools.product(data, repeat=3):
        yield (
            "jpeg",
            [data[c] for c in cs],
            "List the animals in image order. Use only CAT or DOG, separated by commas. Include repeated animals. No other words.",
            ",".join(cs).upper(),
        )


def stress():
    orders = ["YELLOW,BLUE,RED", "RED,BLUE,YELLOW", "RED,YELLOW,RED", "RED,YELLOW,BLUE"]
    for j in range(4):
        for rank in range(8):
            if not j % 2:
                answer = orders[(rank + j) % 4]
                yield (
                    "legacy-triple",
                    [image(c, (561 + j, 420)) for c in answer.split(",")],
                    order,
                    answer,
                )
            else:
                answer = ["RED", "BLUE"][(rank + j // 2) % 2]
                yield "legacy-large", [image(answer, (2400 + j, 1700))], single, answer


def repeat():
    for j in range(10):
        for rank in range(dp):
            c = ["RED", "BLUE"][(j + rank) % 2]
            im = Image.new("RGB", (1664, 1536), c.lower())
            im.putpixel((1, 1), (j, 17, rank))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            yield (
                "repeat-large",
                ["data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()],
                single,
                c,
            )


from threading import Barrier


def send(args):
    idx, (name, imgs, prompt, expected) = args
    rank = 0 if mode == "smoke" else idx % dp
    content = [dict(type="image_url", image_url={"url": x}) for x in imgs] + [
        dict(type="text", text=prompt)
    ]
    body = dict(
        model="dsv41-1214",
        messages=[dict(role="user", content=content)],
        temperature=0,
        chat_template_kwargs={"thinking": False,"enable_thinking": False},
        max_tokens=32,
        stream=True,
        stream_options={"include_usage": True},
    )
    rec = dict(
        mode=mode,
        index=idx,
        name=name,
        rank=None,
        expected=expected,
        text="",
        done=False,
    )
    req = Request(
        root + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    if mode in ("stress", "repeat", "chunk"):
        barrier.wait(timeout=15)
    t = time.perf_counter()
    try:
        with urlopen(req, timeout=450) as r:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    rec["done"] = True
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    raise ValueError(str(obj["error"])[:160])
                if obj.get("usage"):
                    rec["usage"] = obj["usage"]
                for ch in obj.get("choices", []):
                    part = ch.get("delta", {}).get("content")
                    if part:
                        if not rec["text"]:
                            rec["first_ms"] = round(1000 * (time.perf_counter() - t), 2)
                        rec["text"] += part
                    if ch.get("finish_reason"):
                        rec["finish"] = ch["finish_reason"]
    except Exception as e:
        rec["error"] = str(e)[:160]
    rec["ms"] = round(1000 * (time.perf_counter() - t), 2)
    rec["ok"] = (
        rec["done"]
        and rec.get("finish") == "stop"
        and "".join(rec["text"].upper().split()).rstrip(".") == expected
    )
    return rec


with urlopen(root + "/v1/models", timeout=10) as r:
    assert json.load(r)["data"][0]["id"] == "dsv41-1214"
cases = {
    "chunk": lambda: [
        list(triples(1210 + j, 880))[k]
        for j in range(2)
        for k in [5, 7, 11, 15, 19, 21, 22, 23]
    ],
    "serial574": lambda: list(triples(574)),
    "parallel573": lambda: list(triples(573)),
    "stress": lambda: list(stress()),
    "repeat": lambda: list(repeat()),
    "smoke": lambda: list(smoke()),
    "triple": lambda: list(triples(573)),
    "burst": lambda: list(triples(574)),
    "photo": lambda: list(photos()),
    "mixed": lambda: (list(smoke()) + list(triples(575))[::3]) * 2,
}
items = cases[mode]()
width = (
    1 if mode in ("smoke", "triple", "serial574") else (dp if mode == "repeat" else 8)
)
barrier = Barrier(width)
with ThreadPoolExecutor(width) as pool:
    for start in range(0, len(items), width):
        rows = list(pool.map(send, enumerate(items[start : start + width], start)))
        for row in rows:
            print(json.dumps(row), flush=True)
        if not all(x["done"] and x.get("finish") for x in rows):
            sys.exit(2)
