"""Execute the official 1214 vision network, tracing the shapes of matrix operations."""

import io
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from cost import estimate
from ranges import digest
from reference import args, hf, method, sg, vision
from weights import load, weights


def charts():
    left = Image.new("RGB", (756, 420), "white")
    right = left.copy()
    for im, color, heights in [
        (left, "#216688", [125, 185, 148, 233, 265, 325]),
        (right, "#ac4820", [260, 140, 180, 235, 100, 167]),
    ]:
        draw = ImageDraw.Draw(im)
        draw.line((36, 372, 720, 372), fill="#283849", width=5)
        for i, h in enumerate(heights):
            draw.rectangle((65 + i * 111, 370 - h, 137 + i * 111, 370), fill=color)
    pair = Image.new("RGB", (1512, 420))
    pair.paste(left)
    pair.paste(right, (756, 0))
    return left, right, pair


def compare(outputs, rows, cols):
    a, b, c = outputs
    halves = c.view(rows, 2 * cols, -1).chunk(2, dim=1)
    diff = torch.cat([a - halves[0].reshape_as(a), b - halves[1].reshape_as(b)])
    rms = diff.flatten(1).square().mean(1).sqrt()
    assert torch.isfinite(rms).all()
    return {
        "changed": int((rms > 1e-6).sum()),
        "total": len(rms),
        "min": rms.min().item(),
        "max": rms.max().item(),
    }


@torch.inference_mode()
def run():
    torch.set_num_threads(5)
    hashes = json.loads(Path("hashes.json").read_text())
    for i in range(1, 35):
        assert digest(i) == hashes[str(i)]
    inputs = charts()
    inputs[2].save("charts.png")
    shapes = [estimate(*im.size) for im in inputs]
    patches = []
    for im in inputs:
        data = io.BytesIO()
        im.save(data, format="PNG")
        x, *sizes = hf.load_image({"data": data.getvalue()}, args)
        y, *dims = sg.patchify_image(im, args)
        assert dims == sizes and torch.equal(x, y)
        patches.append(x.float())
    with torch.device("meta"):
        vit, align = vision.ViT(args), vision.Aligner(args)
    state = dict(weights(1))
    load(vit.patch_embed, state, "vision.patch_embed.")
    load(vit.norm, state, "vision.norm.")
    load(align, state, "aligner.")
    del state
    log = [[] for _ in inputs]

    def record(group):
        def save(module, xs, _out):
            m = xs[0].numel() // module.in_features
            log[current].append([group, m, module.in_features, module.out_features])

        return save

    def watch(mod, group):
        for x in mod.modules():
            if isinstance(x, torch.nn.Linear):
                x.register_forward_hook(record(group))

    watch(vit.patch_embed, "patch")
    watch(align, "aligner")
    for block in vit.blocks:
        watch(block.attn, "qkvo")
        watch(block.mlp, "mlp")

    sdpa = F.scaled_dot_product_attention

    def attend(q, k, v):
        assert q.shape == k.shape == v.shape
        h, n, d = q.shape
        log[current].append(["attention", h, n, d])
        return sdpa(q, k, v)

    xs, rope = [], []
    for current, row in enumerate(shapes):
        xs.append(vit.patch_embed(patches[current]))
        rope.append(
            vision.get_vision_cos_sin(*row["grid"], vit.rope_dim, vit.rope_theta)
        )
    checks = {"patches": compare(patches, 30, 54), "embedding": compare(xs, 30, 54)}
    with patch.object(F, "scaled_dot_product_attention", attend):
        for i, layer in enumerate(vit.blocks):
            load(layer, dict(weights(i + 3)), f"vision.blocks.{i}.")
            for current in range(len(xs)):
                xs[current] = layer(xs[current], *rope[current])
            if i in (0, 31):
                checks[f"layer_{i + 1}"] = compare(xs, 30, 54)
            layer.to("meta")
    ys = []
    for current, row in enumerate(shapes):
        features = align(vit.norm(xs[current]), *row["grid"])
        ys.append(features)

        def encode(*_, output=features):
            return output

        ref = SimpleNamespace(**dict(weights(2)), encode_image=encode)
        types = hf.image_token_types(*row["cells"])
        assert len(types) == row["positions"]
        span = torch.empty(1, len(types), args.dim)
        img = hf.ImageInput(0, patches[current], *row["grid"], types)
        method("Transformer", "merge_image_embeddings")(ref, [[img]], span)
        assert torch.equal(span[0, types == hf.IMAGE], features)
        counts = defaultdict(int)
        for kind, a, b, c in log[current]:
            counts[kind] += 4 * a * b * b * c if kind == "attention" else 2 * a * b * c
        assert dict(counts) == row["flops"]
        assert len(log[current]) == 3 + 5 * 32
        print(current, list(features.shape), list(span.shape), counts, flush=True)
    checks["aligner"] = compare(ys, 10, 18)
    print(checks)
    assert checks["patches"]["changed"] == 0 and checks["embedding"]["changed"] == 0
    Path("observed.json").write_text(
        json.dumps(
            {
                "torch": str(torch.__version__),
                "shapes": shapes,
                "checks": checks,
                "operations": log,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    run()
