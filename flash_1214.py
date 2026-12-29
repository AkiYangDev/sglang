"""Numerical teaching experiment, not a fused GPU/NPU kernel or a speed test."""

import json
from pathlib import Path

import torch

from ranges import digest, fetch
from reference import args, sg, vision
from varlen_1214 import pictures
from weights import load, weights


def tiled(q, k, v, block, normalize_each=False):
    # All rows are valid, without causal masking. split() handles the last short block.
    out = []
    for query in q.split(block):
        m = query.new_full((len(query), 1), -torch.inf)
        mass = torch.zeros_like(m)
        acc = torch.zeros_like(query)
        for key, value in zip(k.split(block), v.split(block), strict=True):
            scores = (query @ key.T) * query.shape[-1] ** -0.5
            local = scores.amax(dim=1, keepdim=True)
            weights = (scores - local).exp()
            top = torch.maximum(m, local)
            alpha = (m - top).exp()
            beta = (local - top).exp()
            new_mass = alpha * mass + beta * weights.sum(dim=1, keepdim=True)
            if normalize_each:
                # As in the SGLang Triton source, store a normalized running output.
                acc = (mass / new_mass * alpha) * acc + (
                    weights * (beta / new_mass)
                ) @ value
            else:
                acc = alpha * acc + beta * (weights @ value)
            m, mass = top, new_mass
        out.append(acc if normalize_each else acc / mass)
    return torch.cat(out)


def dense(q, k, v):
    scores = (q.double() @ k.double().T) * (q.shape[-1] ** -0.5)
    return scores.softmax(dim=-1) @ v.double()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    hashes = json.loads(Path("hashes.json").read_text())
    for part in (1, 3):
        fetch(part)
        assert digest(part) == hashes[str(part)]
    with torch.device("meta"):
        patch, first = vision.PatchEmbed(args), vision.Block(args)
    load(patch, dict(weights(1)), "vision.patch_embed.")
    load(first, dict(weights(3)), "vision.blocks.0.")
    heads = args.vision_n_heads
    dim = args.vision_dim // heads
    print(
        torch.__version__, "CPU; first vision layer, head 0; FP32 tiled vs FP64 dense"
    )
    for image in pictures():
        patches, h, w, _, _ = sg.patchify_image(image, args)
        hidden = first.norm1(patch(patches.float()))
        cos, sin = vision.get_vision_cos_sin(h, w, dim // 2, args.vision_rope_theta)
        q, k, v = [
            t.view(len(hidden), heads, dim)[:, 0].contiguous()
            for t in first.attn.wqkv(hidden).chunk(3, dim=-1)
        ]
        q = vision.apply_rotary(q[:, None, :], cos, sin)[:, 0]
        k = vision.apply_rotary(k[:, None, :], cos, sin)[:, 0]
        assert q.shape == k.shape == v.shape == (h * w, 64)
        expected = dense(q, k, v)
        print(
            image.size,
            "grid",
            h,
            w,
            "rows",
            len(q),
            "BF16 score bytes, all heads",
            len(q) ** 2 * heads * 2,
        )
        for block in (64, 128):
            for mode in (False, True):
                actual = tiled(q, k, v, block, mode).double()
                error = (actual - expected).abs()
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                print(
                    block,
                    "last" if not mode else "each",
                    "max",
                    f"{error.max():.7g}",
                    "mean",
                    f"{error.mean():.7g}",
                    "tail",
                    len(q) % block,
                )
        # Drop the other complete key blocks to illustrate a change in semantics.
        local = torch.cat(
            [
                dense(a, b, c)
                for a, b, c in zip(
                    q.split(128), k.split(128), v.split(128), strict=True
                )
            ]
        )
        print(
            "independent 128-row windows: max", f"{(local - expected).abs().max():.7g}"
        )


if __name__ == "__main__":
    main()
