"""Check the GPU-resize path against its parent before measuring anything else."""
from pathlib import Path
import os, importlib.util
from types import SimpleNamespace
from PIL import Image
import torch
from sglang.srt.multimodal import deepseek_v41_image_processing as patch

spec = importlib.util.spec_from_file_location(
    "parent_pixels", Path(os.environ["PARENT"]) / "deepseek_v41_image_processing.py"
)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
config = SimpleNamespace(
    vision_patch_size=14, vision_downsample_ratio=3, vision_max_n_token=1024,
    vision_min_pixels=295936, vision_max_wh_ratio=None
)
print(torch.cuda.get_device_name(), torch.__version__)
count = 0
for filename in ("cat.jpeg", "dog.jpeg"):
    with Image.open(Path(os.environ["IMAGES"]) / filename) as img:
        for mode in ("RGB", "L", "P", "RGBA"):
            for size in (img.size, (1, 2048), (2400, 1700)):
                trial = img.resize(size).convert(mode)
                original = trial.tobytes()
                p, plan, *grid = parent.prepare_image_gpu(trial, config)
                q, new_plan, *new_grid = patch.prepare_image_gpu(trial, config)
                assert torch.equal(p, q) and plan == new_plan and grid == new_grid
                assert original == trial.tobytes()
                before = parent.materialize_image_gpu(p.cuda(), plan)
                after = patch.materialize_image_gpu(q.cuda(), new_plan)
                assert torch.equal(before, after) and before.dtype == after.dtype
                count += 1
print("PASS |", count, "cases | raw pixels, plans, grids, CUDA BF16, source pixels")
