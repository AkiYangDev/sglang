"""CPU probes for four pinned source files. No server, weights or accelerator."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps

from check_colors import HERE, inputs

SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
GRID = {"llm_grid", "safe_resize", "solve_resize_ratio", "num_image_tokens"}
CONFIG = SimpleNamespace(vision_patch_size=14, vision_downsample_ratio=3,
                         vision_max_n_token=1024, vision_min_pixels=295936,
                         vision_max_wh_ratio=None)


def functions(path, wanted):
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SOURCES[path.name]["sha256"]:
        raise ValueError(f"Source version mismatch: {path.name}")
    tree = ast.parse(source)
    # Use only named definitions. No model imports, registration or device setup.
    tree.body = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_NORMALIZE_LUT"
                    for t in node.targets))
    ]
    # Input is already a PIL image, the identity branch of to_pil_image.
    env = dict(torch=torch, np=np, math=math, Image=Image, ImageOps=ImageOps,
               to_pil_image=lambda pil: pil)
    exec(compile(tree, path.name, "exec"), env)
    return SimpleNamespace(**{name: env[name] for name in wanted})


def compare_pixels(sg, vl, image, label):
    a, *grid_a = sg.patchify_image(image, CONFIG)
    b, *grid_b = vl.load_image(image, patch_size=14, downsample_ratio=3,
                              max_n_token=1024, min_pixels=295936, max_wh_ratio=None)
    assert grid_a == grid_b == [39, 39, 13, 13]
    assert a.shape == b.shape == (1521, 3, 14, 14)
    assert a.dtype == b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a, b)
    # Deliberately read patch columns before rows. This is a negative control.
    transposed = b.reshape(39, 39, 3, 14, 14).transpose(0, 1).reshape_as(b)
    changed = int((a != transposed).flatten(1).any(1).sum())
    print(f"{label}: CPU paths agree; transposed patch rows = {changed}/1521")
    return changed


def check_slices(pack, cut):
    # A synthetic 556-position prompt: text, image, text, image, text, image, text.
    first = 371
    item = SimpleNamespace(offsets=[(first, first + 183)])
    tags = torch.eye(6)
    rows = pack(tags[0].repeat(169, 1), 13, 13, tags[3], tags[4], tags[5])
    expected = tags[[3] + ([0] * 13 + [4]) * 13 + [5]]
    assert torch.equal(rows, expected)
    for n in range(1, len(rows)):
        left, end = cut(rows, item, first, n)
        right, _ = cut(rows, item, first + n, len(rows) - n)
        tail, _ = cut(rows[n:].clone(), item, first + n, len(rows) - n, first_row=n)
        assert end == n and torch.equal(right, tail)
        assert torch.equal(torch.cat((left, tail)), expected)
    print("183 splits: full image and retained suffix agree")
    damaged = rows.clone()
    damaged[34] = tags[2]
    score = torch.nn.functional.cosine_similarity(
        rows.double().flatten(), damaged.double().flatten(), dim=0
    )
    left, _ = cut(damaged, item, first, 20)
    tail, _ = cut(damaged[20:], item, first + 20, 164, first_row=20)
    bad = torch.where((tail != expected[20:]).any(dim=1))[0].tolist()
    assert torch.equal(left, expected[:20]) and bad == [14]
    print(f"Injected error: cos={score:.6f}, tail row={bad[0]}, prompt row={first+20+bad[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory for four source files")
    parser.add_argument("--download", action="store_true", help="fetch missing pinned files")
    args = parser.parse_args()
    src = args.directory
    if args.download:
        src.mkdir(parents=True, exist_ok=True)
        for name, spec in SOURCES.items():
            if not (src / name).exists():
                with urlopen(spec["url"], timeout=60) as response:
                    data = response.read()
                if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != spec["sha256"]:
                    raise ValueError(f"Download mismatch: {name}")
                with (src / name).open("xb") as f:
                    f.write(data)
    sg = functions(src / "deepseek_v41_image_processing.py",
                   GRID | {"patchify_image", "plan_image_grid", "_plan_image_resize", "to_rgb"})
    vl = functions(src / "mm_preprocess.py", GRID | {"load_image"})
    pack = functions(src / "vision_inputs.py", {"pack_image_span"}).pack_image_span
    cut = functions(src / "mm_schedule.py", {"_slice_item_chunk"})._slice_item_chunk
    for name, raw in zip(("blue", "green", "red"), inputs("bgr")[1], strict=True):
        with Image.open(io.BytesIO(raw)) as image:
            assert compare_pixels(sg, vl, image, name) == 0
    # A square, already aligned to 14 pixels. Colors vary along both axes.
    y, x = np.indices((546, 546))
    image = Image.fromarray(np.stack((x, y, x + y), axis=2).astype(np.uint8))
    assert compare_pixels(sg, vl, image, "coordinate pattern") > 0
    check_slices(pack, cut)


if __name__ == "__main__":
    main()
