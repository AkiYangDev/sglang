"""Trace SmolVLM patch projection and two equal-histogram patches on CPU."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
P = 16
GRID = 32
LEFT, RIGHT = 202, 213
ROW, COL = 7, 8


def bounds(idx):
    y, x = divmod(idx, GRID)
    return (P * x, P * y, P * (x + 1), P * (y + 1))


def image():
    im = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(im).ellipse((80, 80, 431, 431), fill="red")
    return im


def measure(emb, proc, im):
    raw = (
        torch.tensor(list(im.getdata()), dtype=torch.uint8)
        .view(512, 512, 3)
        .permute(2, 0, 1)
    )
    x = proc(images=[[im]], return_tensors="pt")["pixel_values"][0]
    assert x.shape == (1, 3, 512, 512)
    assert torch.equal(x[0], raw.float() / 127.5 - 1)
    taps = {}

    def patch(mod, inputs, out):
        taps["conv"] = out

    def position(mod, inputs, out):
        taps["index"] = inputs[0][0]
        taps["pos"] = out[0]

    a = emb.patch_embedding.register_forward_hook(patch)
    b = emb.position_embedding.register_forward_hook(position)
    try:
        total = emb(x, torch.ones(1, GRID, GRID, dtype=torch.bool))[0]
    finally:
        a.remove()
        b.remove()
    conv = taps["conv"]
    z = conv.flatten(2).transpose(1, 2)[0]
    assert torch.equal(total, z + taps["pos"])
    return raw, x, conv, z, total, taps["index"]


def changed(a, b):
    return (a != b).any(dim=-1).nonzero().flatten().tolist()


def summarize(x, y):
    delta = (x - y).double()
    return {
        "different": int((delta != 0).sum()),
        "max": float(delta.abs().max()),
        "l2": float(delta.norm()),
    }


@torch.inference_mode()
def run(source, folder):
    torch.set_num_threads(4)
    folder.mkdir(exist_ok=True, parents=True)
    kw = {} if source else {"revision": REV}
    proc = AutoProcessor.from_pretrained(
        source or MODEL, use_fast=False, **kw
    ).image_processor
    proc.do_image_splitting = False
    proc.size = {"longest_edge": 512}
    emb = (
        AutoModelForImageTextToText.from_pretrained(
            source or MODEL, dtype=torch.float32, attn_implementation="eager", **kw
        )
        .eval()
        .model.vision_model.embeddings
    )
    layer = emb.patch_embedding
    assert (
        layer.kernel_size == layer.stride == (P, P)
        and layer.groups == 1
        and layer.padding == "valid"
    )
    w, b = layer.weight.double(), layer.bias.double()
    assert w.shape == (768, 3, 16, 16)
    im = image()
    im.save(folder / "red.png")
    _, x, conv, z, total, indices = measure(emb, proc, im)
    # Collect patches by explicit 2-D slicing, independent of the convolution.
    tiles = torch.stack(
        [
            x[0, :, y : y + P, u : u + P]
            for y in range(0, 512, P)
            for u in range(0, 512, P)
        ]
    ).double()
    assert torch.equal(tiles[LEFT].flip(-1), tiles[RIGHT])
    assert torch.equal(tiles[LEFT].mean((1, 2)), tiles[RIGHT].mean((1, 2)))
    assert torch.equal(z[LEFT], conv[0, :, 6, 10]) and torch.equal(
        z[RIGHT], conv[0, :, 6, 21]
    )
    assert torch.equal(z[0], z[2]) and not torch.equal(total[0], total[2])
    correct = tiles.flatten(1) @ w.flatten(1).T + b
    torch.testing.assert_close(correct, z.double(), rtol=1e-4, atol=2e-5)
    interleaved = tiles.permute(0, 2, 3, 1).reshape(GRID**2, -1)
    wrong = interleaved @ w.flatten(1).T + b
    fixed = interleaved @ w.permute(0, 2, 3, 1).reshape(len(b), -1).T + b
    torch.testing.assert_close(correct, fixed, rtol=0, atol=1e-10)
    print(
        "input",
        list(x.shape),
        "kernel",
        list(w.shape),
        "conv",
        list(conv.shape),
        "rows",
        list(z.shape),
    )
    nonwhite = (tiles != 1).flatten(1).any(1).nonzero().flatten().tolist()
    assert changed(correct, wrong) == nonwhite
    print(
        "nonwhite patches", len(nonwhite), "all-white patches", GRID**2 - len(nonwhite)
    )
    print("max error versus FP32", float((correct - z.double()).abs().max()))
    print(
        "interleaved only: mismatched rows",
        len(changed(correct, wrong)),
        "both interleaved max error",
        float((correct - fixed).abs().max()),
    )
    print(
        "white patches 0 and 2: equal before position",
        torch.equal(z[0], z[2]),
        "after",
        torch.equal(total[0], total[2]),
    )
    pairs = {}
    for j in [LEFT, RIGHT]:
        part = im.crop(bounds(j))
        part.save(folder / f"tile-{j}.png")
        n = sum(1 for v in part.getdata() if v == (255, 0, 0))
        assert n == 131
        terms = (tiles[j] * w[0]).sum((1, 2))
        torch.testing.assert_close(terms.sum() + b[0], correct[j, 0])
        pairs[j] = {
            "box": bounds(j),
            "red": n,
            "white": 256 - n,
            "rgb": list(part.getdata()),
            "terms": terms.tolist(),
            "vector": z[j].tolist(),
            "recomputed": correct[j].tolist(),
            "position_id": int(indices[j]),
            "wrong": wrong[j, :4].tolist(),
        }
        print(
            j,
            "red",
            n,
            "white",
            256 - n,
            "RGB subtotals",
            terms.tolist(),
            "bias",
            float(b[0]),
        )
        print("FP32 first four", z[j, :4].tolist(), "FP64 first", float(correct[j, 0]))
    print("pair delta", summarize(z[LEFT], z[RIGHT]))
    # Put a mirrored copy at the original location, holding the position fixed.
    mirrored = im.copy()
    mirrored.paste(im.crop(bounds(RIGHT)), bounds(LEFT))
    _, _, _, mir, mir_total, _ = measure(emb, proc, mirrored)
    assert changed(z, mir) == [LEFT] and torch.equal(mir[LEFT], z[RIGHT])
    assert changed(total, mir_total) == [LEFT] and not torch.equal(
        mir_total[LEFT], total[RIGHT]
    )
    print(
        "mirrored at 202: same as 213 before position",
        torch.equal(mir[LEFT], z[RIGHT]),
        "after",
        torch.equal(mir_total[LEFT], total[RIGHT]),
    )
    edits = {}
    for r, c in [(ROW, COL), (ROW, COL + 1), (ROW - 1, COL + 2)]:
        test = im.copy()
        x0, y0, _, _ = bounds(LEFT)
        xy = (x0 + c, y0 + r)
        assert im.getpixel(xy) == (255, 0, 0)
        test.putpixel(xy, (255, 255, 255))
        _, _, _, new, new_total, _ = measure(emb, proc, test)
        assert changed(z, new) == changed(total, new_total) == [LEFT]
        delta = new[LEFT].double() - z[LEFT].double()
        prediction = 2 * (w[:, 1, r, c] + w[:, 2, r, c])
        torch.testing.assert_close(prediction, delta, rtol=1e-4, atol=2e-5)
        print(
            "red to white",
            xy,
            "local",
            r,
            c,
            "delta[0]",
            float(delta[0]),
            "prediction",
            float(prediction[0]),
        )
        edits[f"{r},{c}"] = {
            "xy": xy,
            "before": im.getpixel(xy),
            "after": test.getpixel(xy),
            "new": new[LEFT, :4].tolist(),
            "delta": delta[:4].tolist(),
            "predicted": prediction[:4].tolist(),
            "coeff": w[0, :, r, c].tolist(),
            "max_error": float((prediction - delta).abs().max()),
        }
    print("position ids for 202 and 213", int(indices[LEFT]), int(indices[RIGHT]))
    result = {
        "pair": pairs,
        "edits": edits,
        "pair_difference": summarize(z[LEFT], z[RIGHT]),
        "max_error": float((correct - z.double()).abs().max()),
        "order_error": float((fixed - correct).abs().max()),
        "wrong_rows": changed(correct, wrong),
        "weight": w[:4].tolist(),
        "bias": b[:4].tolist(),
        "indices": indices.tolist(),
        "normalized": tiles[LEFT].tolist(),
        "means": list(proc.image_mean),
        "std": list(proc.image_std),
        "scale": float(proc.rescale_factor),
        "shapes": [list(t.shape) for t in [x, w, conv, z]],
        "same_content": {
            "before": summarize(mir[LEFT], z[RIGHT]),
            "after": summarize(mir_total[LEFT], total[RIGHT]),
        },
    }
    (folder / "patch.json").write_text(json.dumps(result, allow_nan=False), "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir")
    p.add_argument("--out", type=Path, default=Path("results"))
    opts = p.parse_args()
    run(opts.model_dir, opts.out)
