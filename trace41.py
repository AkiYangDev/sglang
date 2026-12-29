"""CPU checks. No model weights. Use Python 3.12+, torch, Pillow, numpy."""
import ast
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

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
    exec(compile(ast.Module([f], []), "hf_model.py", "exec"), env)
    return env[fn]


hf = load("hf_image_processor")
sg = load("deepseek_v41_image_processing")
vision = load("hf_vision")
cfg = json.loads((root / "hf_config.json").read_text())
v, t = cfg["vision_config"], cfg["text_config"]
args = SimpleNamespace(
    vision_n_layers=v["num_hidden_layers"], vision_dim=v["hidden_size"],
    vision_patch_size=v["patch_size"], vision_n_heads=v["num_attention_heads"],
    vision_inter_dim=v["intermediate_size"], vision_rope_theta=v["rope_theta"],
    vision_max_wh_ratio=v["max_wh_ratio"], vision_min_pixels=v["min_pixels"],
    vision_max_n_token=v["max_image_tokens"], vision_downsample_ratio=v["downsample_ratio"],
    dim=t["hidden_size"],
)


def check_image(w, h, color):
    im = Image.new("RGB", (w, h), color)
    data = io.BytesIO()
    im.save(data, format="PNG")
    x, a, b, m, n = hf.load_image({"data": data.getvalue()}, args)
    s, *dims = sg.patchify_image(im, args)
    assert dims == [a, b, m, n] and torch.equal(x, s)
    types = hf.image_token_types(m, n)
    assert torch.equal(types, sg.image_token_types(m, n))
    assert types.numel() == m * (n + 1) + 2 <= args.vision_max_n_token
    # Inspect the real Aligner input to w1 with one channel of patch numbers.
    tiny = SimpleNamespace(vision_downsample_ratio=3, vision_dim=1, dim=1)
    align = vision.Aligner(tiny)
    captured = []
    align.w1.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
    align(torch.arange(1, a * b + 1).float()[:, None], a, b)
    groups = captured[0].long()
    assert groups.shape == (m * n, 9)
    assert groups[groups != 0].sort().values.tolist() == list(range(1, a * b + 1))
    # Replace image features by counters and delimiters by negative markers.
    fake = SimpleNamespace(image_start=torch.tensor(-1.), image_newline=torch.tensor(-2.),
                           image_end=torch.tensor(-3.), encode_image=lambda *_: torch.arange(1., m*n+1)[:, None])
    sample = hf.ImageInput(1, x, a, b, types)
    rows = torch.zeros(1, types.numel()+2, 1)
    method("Transformer", "merge_image_embeddings")(fake, [[sample]], rows)
    span = rows[0, 1:-1, 0].int()
    assert span[0] == -1 and span[-1] == -3
    assert span[1:-1].reshape(m, n+1)[:, -1].eq(-2).all()
    assert span[types == hf.IMAGE].tolist() == list(range(1, m*n+1))
    return dict(width=w, height=h, color=color, grid=[a,b], cells=[m,n], length=len(types),
                first=groups[0].tolist(), last=groups[-1].tolist(), layout=span.tolist())


def shapes():
    # Meta tensors carry shapes only. No numeric attention computation.
    out = []
    with torch.device("meta"):
        vit, align = vision.ViT(args), vision.Aligner(args)
        for layer in vit.blocks:
            layer.register_forward_hook(lambda mod, ins, result: out.append(list(result.shape)))
        x = vit(torch.empty(1540, 3, 14, 14), 28, 55)
        y = align(x, 28, 55)
    assert out == [[1540, 1024]] * 32 and list(y.shape) == [190, 5120]
    return dict(blocks=out, aligner=list(y.shape))


def gate():
    # Identical inputs, three mock scores, select two. No trained parameters.
    raw = torch.tensor([0.9, 0.8, 0.7])
    mock = SimpleNamespace(weight=torch.expm1(raw.square()).log()[:, None],
                           gate_temp=1., score_func="sqrtsoftplus", bias=torch.zeros(3),
                           bias_vl=torch.tensor([0., 0., 0.3]), topk=2,
                           norm_topk_prob=True, route_scale=t["routed_scaling_factor"])
    weights, ids = method("Gate", "forward")(mock, torch.ones(2, 1), torch.tensor([False, True]))
    assert ids.tolist() == [[0,1],[2,0]]
    chosen = raw[ids]
    torch.testing.assert_close(weights, chosen / chosen.sum(1, keepdim=True) * 1.5)
    return dict(experts=ids.tolist(), weights=weights.tolist())


if __name__ == "__main__":
    torch.set_num_threads(2)
    cases = [check_image(w,h,"red") for w,h in [(640,320),(320,640),(544,544),(1344,1344),(2400,1700)]]
    blue = check_image(640,320,"blue")
    assert dict(blue, color="red") == cases[0]
    print(json.dumps(dict(cases=cases+[blue], shapes=shapes(), toy_gate=gate()), indent=1))

