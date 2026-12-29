"""Simulate two rounding contracts, without benchmarking any fused kernel."""

import torch
import torch.nn.functional as F

from first_block import inputs

with torch.inference_mode():
    x, b, cos, sin = inputs()
    h = b.norm2(x + b.attn(b.norm1(x), cos, sin))
    g, u = b.mlp.w1(h).bfloat16().float().chunk(2, -1)
    activated = F.silu(g)
    rounded = activated.bfloat16().float()
    early = (rounded * u).bfloat16()
    late = (activated * u).bfloat16()
    tiles = []
    for a, v in zip(g.split(256, -1), u.split(256, -1), strict=True):
        tiles.append((F.silu(a).bfloat16().float() * v).bfloat16())
    assert torch.equal(torch.cat(tiles, -1), early)
    delta = (early.float() - late.float()).abs()
    i, j = map(int, torch.unravel_index(delta.argmax(), delta.shape))
    print("shape", tuple(g.shape), "BF16 bytes", 2 * g.numel(), "tile matches", True)
    print(
        "different",
        int(delta.count_nonzero()),
        "of",
        g.numel(),
        "max",
        delta.max().item(),
    )
    print("row", i, "column", j)
    for name, t in zip(
        ["gate", "up", "silu", "rounded", "early", "late"],
        [g, u, activated, rounded, early, late],
        strict=True,
    ):
        print(name, t[i, j].item())

    # Compare both choices with the unrounded product for these same gate/up values.
    ref = activated * u
    for tag, t in [("early", early), ("late", late)]:
        y = t.float()
        print(
            tag,
            "product relative pct",
            round(float(100 * (y - ref).norm() / ref.norm()), 6),
        )
    z1, z2 = b.mlp.w2(early.float()), b.mlp.w2(late.float())
    print(
        "after w2 relative pct vs early",
        round(float(100 * (z2 - z1).norm() / z1.norm()), 6),
    )
    print("after w2 max abs", round(float((z2 - z1).abs().max()), 7))
