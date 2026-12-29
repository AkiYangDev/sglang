"""Compare input rounding with all matrix operations held at FP32 on CPU."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from reference import sg

torch.set_num_threads(1)
p = torch.arange(256, dtype=torch.uint8)


def norm(x):
    return (x / 255 - 0.5) / 0.5


ideal = norm(p.float())
ref = ideal.bfloat16()
early = norm(p.bfloat16())
lut = sg.unpack_patches(p)
assert torch.equal(lut.view(torch.int16), ref.view(torch.int16))
print("lut mismatches 0; early mismatches", int((early != ref).sum()))
for i in [127, 128, 129]:
    print(i, ideal[i].item(), ref[i].item(), early[i].item())

types = [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]
for dtype in types:
    print(dtype, torch.finfo(dtype).eps, torch.finfo(dtype).max,
          torch.tensor([1.003, 70000.]).to(dtype).float().tolist())
small = torch.tensor([0.00001, 0.00002, 0.00003])
for mx in (small.max(), torch.tensor(100.0)):
    scale = mx / 448.
    print("max", float(mx), ((small/scale).to(torch.float8_e4m3fn).float()*scale).tolist())

if "--weights" in sys.argv:
    from ranges import fetch, digest
    from weights import weights

    fetch(1)
    assert digest(1) == json.loads(Path("hashes.json").read_text())["1"]
    state = {k.split(".")[-1]: v for k, v in weights(1) if k.startswith("vision.patch_embed.")}
    ids = torch.arange(64*588).reshape(64, 588) % 256
    x = ideal[ids]
    y = F.linear(x, **state)

    def score(label, rounded):
        delta = F.linear(rounded, **state) - y
        rms = lambda t: t.square().mean().sqrt().item()
        print(label, "input RMS %.8g; output RMS %.8g; output max %.8g" %
              (rms(rounded-x), rms(delta), delta.abs().max().item()))

    for dtype in types:
        score(str(dtype), x.to(dtype).float())
    score("early bf16", early[ids].float())
    score("LUT", lut[ids].float())
