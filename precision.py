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

types = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
]
for dtype in types:
    print(
        dtype,
        torch.finfo(dtype).eps,
        torch.finfo(dtype).max,
        torch.tensor([1.003, 70000.0]).to(dtype).float().tolist(),
    )
small = torch.tensor([0.00001, 0.00002, 0.00003])
for mx in (small.max(), torch.tensor(100.0)):
    scale = mx / 448.0
    print(
        "max",
        float(mx),
        ((small / scale).to(torch.float8_e4m3fn).float() * scale).tolist(),
    )

if "--weights" in sys.argv:
    from ranges import fetch, digest
    from weights import weights

    fetch(1)
    assert digest(1) == json.loads(Path("hashes.json").read_text())["1"]
    state = {
        k.split(".")[-1]: v
        for k, v in weights(1)
        if k.startswith("vision.patch_embed.")
    }
    ids = torch.arange(64 * 588).reshape(64, 588) % 256
    x = ideal[ids]
    y = F.linear(x, **state)

    def score(label, rounded):
        delta = F.linear(rounded, **state) - y
        rms = lambda t: t.square().mean().sqrt().item()
        print(
            label,
            "input RMS %.8g; output RMS %.8g; output max %.8g"
            % (rms(rounded - x), rms(delta), delta.abs().max().item()),
        )

    for dtype in types:
        score(str(dtype), x.to(dtype).float())
    score("early bf16", early[ids].float())
    score("LUT", lut[ids].float())

    # Uniform patches expose the impact of rounding at the exact pixel in the article.
    for pixel in [0, 127, 128, 129, 255]:
        base = torch.full((1, 588), ref[pixel].item())
        alt = torch.full_like(base, early[pixel].item())
        err = F.linear(alt, **state) - F.linear(base, **state)
        check = (alt[0, 0] - base[0, 0]) * state["weight"].sum(dim=1)
        torch.testing.assert_close(err[0], check, atol=2e-6, rtol=1e-4)
        idx = err.abs().argmax().item()
        print(
            "gray",
            pixel,
            "max error",
            err.abs().max().item(),
            "output index",
            idx,
            "weight sum",
            state["weight"][idx].sum().item(),
        )
    low = torch.tensor([2.0**-9, 2.0**-10, 0.00003 * 448 / 100])
    print("E4M3FN near zero", low.to(torch.float8_e4m3fn).float().tolist())
