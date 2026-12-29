"""Dense matrix FLOPs for DeepSeek-V4.1-Flash-1214. No weights required."""

import json
from pathlib import Path

from reference import args, hf, sg

SIZES = [
    (756, 420),
    (757, 420),
    (770, 420),
    (771, 420),
    (798, 420),
    (799, 420),
    (1512, 420),
    (640, 320),
    (320, 640),
    (320, 160),
    (544, 544),
    (574, 424),
    (2400, 1700),
    (1344, 1344),
    (4096, 4096),
    (1920, 1080),
    (3840, 2160),
    (1280, 640),
    (756, 840),
]


def estimate(w, h):
    assert w > 0 and h > 0
    rows, cols, height, width = hf.plan_image_grid(w, h, args)
    assert sg.plan_image_grid(w, h, args) == (rows, cols, height, width)
    p = args.vision_patch_size
    a, b = height // p, width // p
    n = a * b
    m = rows * cols
    length = m + rows + 2
    assert (
        length
        == len(hf.image_token_types(rows, cols))
        == sg.num_image_tokens(rows, cols)
    )
    d, f, k, L = args.vision_dim, args.vision_inter_dim, args.dim, args.vision_n_layers
    r = args.vision_downsample_ratio
    assert (a + r - 1) // r == rows and (b + r - 1) // r == cols
    matmuls = {
        "patch": 2 * n * 3 * p * p * d,
        "qkvo": L * 8 * n * d * d,
        "attention": L * 4 * n * n * d,
        "mlp": L * 6 * n * d * f,
        "aligner": 2 * m * (r * r * d * k + k * k),
    }
    return {
        "original": [w, h],
        "canvas": [width, height],
        "grid": [a, b],
        "cells": [rows, cols],
        "patches": n,
        "content": m,
        "positions": length,
        "pairs": n * n,
        "flops": matmuls,
        "total": sum(matmuls.values()),
    }


if __name__ == "__main__":
    table = [estimate(w, h) for w, h in SIZES]
    for row in table:
        print(
            row["original"],
            row["canvas"],
            row["grid"],
            row["cells"],
            row["positions"],
            row["patches"],
            round(row["total"] / 1e12, 4),
        )
    Path("sizes.json").write_text(json.dumps(table, indent=2))
