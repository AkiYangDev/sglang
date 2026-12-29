"""One 1214 vision head on CPU. Compare layouts without claiming device timings."""

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from ranges import digest, fetch
from reference import args, sg, vision
from varlen import (
    attend,
    blocks,
    boundaries,
    ledger,
    packed,
    padded,
    segmented,
    separate,
)
from weights import load, weights


def pictures():
    for size, color in [
        ((384, 384), "red"),
        ((756, 420), "lime"),
        ((1512, 420), "blue"),
    ]:
        image = Image.new("RGB", size, color)
        ImageDraw.Draw(image).rectangle((25, 35, 225, 180), fill="white")
        yield image


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    hashes = json.loads(Path("hashes.json").read_text())
    for part in (1, 3):
        fetch(part)
        assert digest(part) == hashes[str(part)]
    with torch.device("meta"):
        patch, first = vision.PatchEmbed(args), vision.Block(args)
    load(patch, dict(weights(1)), "vision.patch_embed.")
    load(first, dict(weights(3)), "vision.blocks.0.")
    heads = args.vision_n_heads
    dim = args.vision_dim // heads
    xs = []
    print("CPU", torch.__version__, "FP32, first layer, head 0")
    for image in pictures():
        p, h, w, lh, lw = sg.patchify_image(image, args)
        x = first.norm1(patch(p.float()))
        cos, sin = vision.get_vision_cos_sin(h, w, dim // 2, args.vision_rope_theta)
        q, k, v = [
            t.reshape(len(x), heads, dim) for t in first.attn.wqkv(x).chunk(3, dim=-1)
        ]
        q, k = vision.apply_rotary(q, cos, sin), vision.apply_rotary(k, cos, sin)
        xs.append(tuple(t[:, :1].contiguous() for t in (q, k, v)))
        print(
            image.size,
            "grid",
            h,
            w,
            "patches",
            len(p),
            "LLM positions",
            sg.num_image_tokens(lh, lw),
        )
    lengths = [len(q) for q, _, _ in xs]
    assert lengths == [1521, 1620, 3240]
    ledger(lengths)
    cu = boundaries(lengths)
    qkv = packed(xs)
    expected = separate(xs)

    def compare(name, out, correct=True):
        delta = (out - expected).abs().split(lengths)
        print(name, "max abs error per image", [float(x.max()) for x in delta])
        if correct:
            torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-5)
        else:
            assert delta[0].max() > 2e-5

    compare("padded + mask", padded(xs))
    compare("segmented", segmented(qkv, cu))
    compare("dense block mask", blocks(qkv, cu))
    compare("padded, no mask", padded(xs, False), False)
    compare("no boundaries", attend(*qkv), False)
    moved = cu.clone()
    moved[1] += 1
    wrong = segmented(qkv, moved)
    compare("one row across boundary", wrong, False)
    per_row = (wrong - expected).abs().flatten(1).amax(1)
    print("largest error at global row (0-based)", int(per_row.argmax()))
    print("A last, B first, B second", [float(e) for e in per_row[1520:1523]])


if __name__ == "__main__":
    run()
