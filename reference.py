"""CPU checks. No model weights. Use Python 3.12+, torch, Pillow, numpy."""

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import torch.nn.functional as F

root = Path("source")
root.mkdir(exist_ok=True)
for name, src in json.loads(Path("manifest.json").read_text()).items():
    path = root / name
    if not path.exists():
        with urlopen(src["url"], timeout=60) as response:
            path.write_bytes(response.read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == src["sha256"], name


def load(name):
    spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def method(cls, fn):
    # Run the selected reference method without importing distributed kernels.
    tree = ast.parse((root / "hf_model.py").read_text("utf8"))
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    f = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == fn)
    env = dict(vars(hf), F=F, linear=F.linear)
    # Only the pinned, hash-verified merge method is needed from this module.
    exec(compile(ast.Module([f], []), "hf_model.py", "exec"), env)  # noqa: S102
    return env[fn]


hf = load("hf_image_processor")
sg = load("deepseek_v41_image_processing")
vision = load("hf_vision")
cfg = json.loads((root / "hf_config.json").read_text())
v, t = cfg["vision_config"], cfg["text_config"]
args = SimpleNamespace(
    vision_n_layers=v["num_hidden_layers"],
    vision_dim=v["hidden_size"],
    vision_patch_size=v["patch_size"],
    vision_n_heads=v["num_attention_heads"],
    vision_inter_dim=v["intermediate_size"],
    vision_rope_theta=v["rope_theta"],
    vision_max_wh_ratio=v["max_wh_ratio"],
    vision_min_pixels=v["min_pixels"],
    vision_max_n_token=v["max_image_tokens"],
    vision_downsample_ratio=v["downsample_ratio"],
    dim=t["hidden_size"],
)
