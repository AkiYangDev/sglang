"""Inspect six recorded requests and exercise a controlled row and logits example."""

import base64
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLORS = {"r": (255, 0, 0), "g": (0, 255, 0), "b": (0, 0, 255)}


def inputs(case):
    body = (HERE / f"{case}.json").read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    content = json.loads(body)["messages"][0]["content"]
    images = [base64.b64decode(p["image_url"]["url"].split(",")[1], validate=True)
              for p in content if p["type"] == "image_url"]
    return digest, images


def check_requests():
    records = json.loads((HERE / "answers.json").read_text(encoding="utf-8"))
    for case in ("rgb", "bgr"):
        digest, images = inputs(case)
        assert len(images) == 3
        print(case, digest[:12], "PNG bytes:", *map(len, images))
        for policy in ("sg-default", "sg", "vl"):
            group = records[policy][case]
            assert group["case"] == case and group["sha256"] == digest
            row, = group["rows"]
            assert not row.get("error") and row["finish"] == "stop"
            print(f"  {policy:10}", row["prompt"], row["output"],
                  len(row["content_ms"]), row["text"])
    assert inputs("rgb")[1] == inputs("bgr")[1][::-1]


def check_pixels():
    from PIL import Image

    for case in ("rgb", "bgr"):
        for letter, data in zip(case, inputs(case)[1], strict=True):
            with Image.open(io.BytesIO(data)) as image:
                assert image.mode == "RGB" and image.size == (384, 384)
                assert image.getextrema() == tuple((v, v) for v in COLORS[letter])
    print("Pixels: both orders match the three solid RGB colors.")


def one_bad_row():
    # Toy rows are unit vectors. Special markers have their own coordinates.
    reference = [3]
    for _ in range(13):
        reference.extend([0] * 13 + [4])
    reference.append(5)
    observed = reference.copy()
    observed[34] = 2
    wrong = [i for i, pair in enumerate(zip(reference, observed)) if pair[0] != pair[1]]
    # Dot product of two one-hot rows equals 1 for a match, 0 otherwise.
    cosine = (len(reference) - len(wrong)) / len(reference)
    assert len(reference) == 184 and wrong == [34]
    print(f"Injected error: cos={cosine:.6f}, image_row={wrong[0]},",
          f"grid={divmod(wrong[0] - 1, 14)}, request_row={371 + wrong[0]}")


def scores():
    for base, candidate in [([3.00, 2.50], [2.97, 2.53]),
                            ([3.00, 2.96], [2.97, 2.99])]:
        assert all(math.isfinite(x) for x in base + candidate)
        eps = max(abs(a - b) for a, b in zip(base, candidate))
        margin = base[0] - base[1]
        print(f"Toy scores: margin={margin:.2f}, max_error={eps:.2f},",
              f"winner={['A', 'B'][candidate.index(max(candidate))]}")


if __name__ == "__main__":
    check_requests()
    try:
        check_pixels()
    except ModuleNotFoundError as exc:
        if exc.name != "PIL":
            raise
        print("Pixel checks skipped. Install Pillow to enable them.")
    one_bad_row()
    scores()
