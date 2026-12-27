"""Reproduce model preprocessing without language inference."""

from pathlib import Path
from types import SimpleNamespace
import base64
import io
import json
import sys
import runpy
from PIL import Image
import torch

sys.path.insert(0, "/work")
from padding import COLORS, fixture

cfg = json.loads(Path("/weights/config.json").read_text())["vision_config"]
args = SimpleNamespace(
    vision_patch_size=cfg["patch_size"],
    vision_min_pixels=cfg["min_pixels"],
    vision_max_wh_ratio=cfg["max_wh_ratio"],
    vision_downsample_ratio=cfg["downsample_ratio"],
    vision_max_n_token=cfg["max_image_tokens"],
)
cpu = runpy.run_path(
    "/work/python/sglang/srt/multimodal/deepseek_v41_image_processing.py"
)
device = sys.argv[1]
if device == "npu":
    import torch_npu
    from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
        prepare_image_npu,
        materialize_image_npu,
    )

    torch.npu.set_device(0)

print("patchify |", device, "RGB -> BF16")
print("color   case     content    canvas      grid    LLM   mismatched vs 574")
for color in COLORS:
    results = {}
    for case in ("574", "573", "right", "full", "left"):
        data = fixture(color, case)["image_url"]["url"].split(",")[1]
        pic = Image.open(io.BytesIO(base64.b64decode(data)))
        plan, _, _ = cpu["_plan_image_resize"](*pic.size, args)
        patches, h, w, lh, lw = cpu["patchify_image"](pic, args)
        if device == "npu":
            pixels, npu_plan, *_ = prepare_image_npu(pic, args)
            actual = materialize_image_npu(pixels.npu(), npu_plan).cpu()
            torch.testing.assert_close(actual, patches, atol=0, rtol=0)
            patches = actual
        results[case] = patches
        diff = (patches != results["574"]).sum().item()
        print(
            f"{color:<8}{case:<9}{plan['resize_w']}x{plan['resize_h']}    "
            f"{plan['width']}x{plan['height']}    {w}x{h}   {lw}x{lh}   {diff:>10}"
        )
    assert torch.equal(results["right"], results["573"])
    assert torch.equal(results["full"], results["574"])
    assert (results["574"] != results["573"]).sum().item() == 3 * 476
print("PASS  573 == right, 574 == full, 1428 differing BF16 elements per RGB input")
