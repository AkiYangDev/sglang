"""Shared fixture: one image and the first 1214 vision block. CPU, FP32."""

import json
from pathlib import Path

import torch
from PIL import Image

from ranges import digest, fetch
from reference import args, sg, vision
from weights import load, weights


def inputs():
    torch.set_num_threads(4)
    hashes = json.loads(Path("hashes.json").read_text())
    for i in [1, 3]:
        fetch(i)
        assert digest(i) == hashes[str(i)]
    with torch.device("meta"):
        embed, block = vision.PatchEmbed(args), vision.Block(args)
    load(embed, dict(weights(1)), "vision.patch_embed.")
    load(block, dict(weights(3)), "vision.blocks.0.")
    with Image.open("red.png") as im:
        p, h, w, _, _ = sg.patchify_image(im, args)
    x = embed(p.float())
    cos, sin = vision.get_vision_cos_sin(
        h, w, args.vision_dim // args.vision_n_heads // 2, args.vision_rope_theta
    )
    return x, block, cos, sin
