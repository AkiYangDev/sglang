"""Compare SGLang's two-pass resize math with Pillow on a CPU (no NPU timing)."""

import argparse
import ast
import math
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
CONFIG = SimpleNamespace(vision_patch_size=14, vision_downsample_ratio=3,
                         vision_max_n_token=1024, vision_min_pixels=295936,
                         vision_max_wh_ratio=None)


def load(path, digest, names):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Use {path.name} at commit 98dcd6e0dd")
    tree = ast.parse(raw)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                selected.append(node)
    if len(selected) != len(names):
        raise ValueError("Source selection mismatch")
    tree.body = selected
    exec(compile(tree, str(path), "exec"), globals())


def load_functions(directory):
    load(directory / "deepseek_v41_image_processing.py",
         "4e3481850b8a2da5697efcdb810cafc453087f261045ea8d1c129cc4f946c464",
         {"_plan_image_resize", "plan_image_grid", "safe_resize", "llm_grid",
          "solve_resize_ratio", "num_image_tokens", "patchify_image", "to_rgb"})
    load(directory / "vision_preprocess.py",
         "8b597fe217ade238d339f513b3dea4ee188073930ced47729397855a8f84bd65",
         {"IMAGE_PAD_VALUE", "_MAX_DOWNSCALE", "_RESIZE_FILTER_CACHE_SIZE",
          "UINT8_MAX", "_PIXEL_MIDPOINT", "_PIL_PRECISION_BITS",
          "_PIL_ROUNDING_BIAS", "_BICUBIC_RADIUS", "_BICUBIC_A",
          "prepare_image_npu", "_bicubic_coefficients", "_resize_filters",
          "_round_pixels", "_resize_axis", "_pad_image", "pack_rgb_patches",
          "patchify_pil_bytes", "normalize_patches"})


def check(rgb):
    h, w, _ = rgb.shape
    p, _, _ = _plan_image_resize(w, h, CONFIG)
    canvas = (p["height"], p["width"])
    target = (p["resize_h"], p["resize_w"])
    n = 3 * math.prod(canvas)
    print(f"{w}x{h} -> {target[1]}x{target[0]} on {canvas[1]}x{canvas[0]} "
          f"RGB={rgb.nbytes} U8={n} BF16={2*n}")
    item = prepare_image_npu(rgb, CONFIG)
    if item is None:
        print("  CPU fallback: skipped device resize math")
        return
    pixels, plan, *_ = item
    # Mirror the non-arch22 path on CPU; use the original filter functions.
    horizontal, vertical = _resize_filters(
        (w, target[1]), (h, target[0]), pixels.device, 0)
    out = _resize_axis(pixels, 1, horizontal, False)
    out = _resize_axis(out, 0, vertical, False)
    if target != canvas:
        out = _pad_image(out, plan, False)
    patches = pack_rgb_patches(out, CONFIG.vision_patch_size)
    image = Image.fromarray(rgb)
    expected = patchify_pil_bytes(image, CONFIG)[0]
    ref = patchify_image(image, CONFIG)[0]
    actual = normalize_patches(patches)
    if patches.shape != expected.shape or actual.shape != ref.shape:
        raise ValueError("Unexpected patch shape")
    byte_diff = torch.count_nonzero(patches != expected).item()
    value_diff = torch.count_nonzero(actual != ref).item()
    print(f"  elements={patches.numel()} byte_diff={byte_diff} bf16_diff={value_diff}")
    if byte_diff or value_diff:
        raise ValueError("Inspect differences before accepting this change")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE)
    parser.add_argument("--jpeg", type=Path, help="Optional plain RGB JPEG, orientation 1")
    args = parser.parse_args()
    torch.set_num_threads(1)
    load_functions(args.source)
    ramp = torch.arange(256, dtype=torch.uint8)
    if not torch.equal(normalize_patches(ramp), ((ramp.float()/255 - 0.5)/0.5).bfloat16()):
        raise ValueError("Gray level mismatch")
    print("256 gray levels: CPU BF16 match")
    if args.jpeg:
        with Image.open(args.jpeg) as image:
            if image.format != "JPEG" or image.mode != "RGB" or image.getexif().get(274, 1) != 1:
                raise ValueError("Use an upright RGB JPEG")
            check(np.array(image))
    else:
        rng = np.random.default_rng(1214)
        for w, h in [(574, 424), (573, 424), (2400, 1700), (4096, 3072)]:
            check(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
