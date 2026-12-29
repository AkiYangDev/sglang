"""Per-key leave-one-out experiment on the first vision attention layer."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
GRID = 32
N = GRID**2
CORNER, CENTER = 0, 528


def image():
    im = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(im).ellipse((80, 80, 431, 431), fill="red")
    return im


def capture(model, forward):
    """Read the actual FP32 tensors before the heads are mixed."""
    saved = {}
    handles = []

    def hook(name):
        def record(module, inputs, output):
            saved[name] = (inputs[0] if name in ("x", "joined") else output)[0].clone()

        return record

    for name, mod in [
        ("x", model.q_proj),
        ("q", model.q_proj),
        ("k", model.k_proj),
        ("v", model.v_proj),
        ("joined", model.out_proj),
    ]:
        handles.append(mod.register_forward_hook(hook(name)))
    try:
        forward()
    finally:
        for handle in handles:
            handle.remove()
    return saved


def analyze(scores, values, actual):
    weights = scores.softmax(-1)
    o = weights @ values
    torch.testing.assert_close(o, actual.double(), atol=2e-5, rtol=1e-4)
    # Remove each key separately, then normalize the weights again.
    distance = (values - o).norm(dim=-1)
    effect = weights / (1 - weights) * distance
    # Check all 1024 predictions by directly recomputing the masked softmax.
    masked = scores.repeat(N, 1)
    masked.fill_diagonal_(-torch.inf)
    direct = masked.softmax(-1) @ values
    torch.testing.assert_close(effect, (direct - o).norm(dim=-1), atol=1e-12, rtol=1e-9)
    a = int(weights.argmax())
    b = int(effect.argmax())
    return {
        "weight": weights.tolist(),
        "score": scores.tolist(),
        "distance": distance.tolist(),
        "effect": effect.tolist(),
        "weight_peaks": (weights == weights[a]).nonzero().flatten().tolist(),
        "effect_peaks": (effect == effect[b]).nonzero().flatten().tolist(),
        "bright": a,
        "largest": b,
        "ratio": float(effect[b] / effect[a]),
        "error": float((o - actual).abs().max()),
        "out": o.tolist(),
    }


def verify(attn, data, main_row):
    """Run selected masks in the real FP32 module and copy one normalized row for a control."""
    x = data["x"]
    a, b = main_row["bright"], main_row["largest"]
    print("selected keys", a, b)
    mask = torch.zeros(1, attn.num_heads, N, N)

    def run(features):
        out = {}

        def keep(module, args):
            out["head"] = args[0][0, 0, : attn.head_dim].clone()

        handle = attn.out_proj.register_forward_pre_hook(keep)
        try:
            _, weights = attn(features[None], attention_mask=mask)
            return out["head"], weights[0, 0, 0]
        finally:
            handle.remove()

    base, weights = run(x)
    assert torch.equal(base, data["joined"][0, : attn.head_dim])
    details = {}
    for j in (a, b):
        mask[0, 0, 0, j] = -torch.inf
        head, w = run(x)
        mask.zero_()
        assert w[j] == 0
        observed = (head - base).norm().item()
        print(
            f"key {j}   weight {weights[j].item():.9f}   measured {observed:.9f}   predicted {main_row['effect'][j]:.9f}"
        )
        assert abs(observed - main_row["effect"][j]) < 2e-6
        details[str(j)] = {
            "delta": observed,
            "original": weights[j].item(),
            "masked": w[j].item(),
            "head": head.tolist(),
        }
    same = x.clone()
    same[b] = same[a]
    _, tied = run(same)
    assert tied[a] == tied[b]
    print("copy normalized row, new weights", tied[a].item(), tied[b].item())
    return {
        "original_head": base.tolist(),
        "masks": details,
        "tied_weight": tied[a].item(),
    }


@torch.inference_mode()
def main(source, folder):
    torch.set_num_threads(6)
    folder.mkdir(parents=True, exist_ok=True)
    load = {} if source else {"revision": REVISION}
    proc = AutoProcessor.from_pretrained(
        source or REPO, use_fast=False, **load
    ).image_processor
    proc.do_image_splitting = False
    proc.size = {"longest_edge": 512}
    im = image()
    im.save(folder / "red.png")
    pixels = proc(images=[[im]], return_tensors="pt")["pixel_values"][0]
    assert pixels.shape == (1, 3, 512, 512)
    vit = (
        AutoModelForImageTextToText.from_pretrained(
            source or REPO, dtype=torch.float32, attn_implementation="eager", **load
        )
        .eval()
        .model.vision_model
    )
    attn = vit.encoder.layers[0].self_attn
    position_ids = []
    handle = vit.embeddings.position_embedding.register_forward_pre_hook(
        lambda module, inputs: position_ids.extend(inputs[0][0].tolist())
    )
    try:
        data = capture(attn, lambda: vit(pixel_values=pixels))
    finally:
        handle.remove()
    heads, d = attn.num_heads, attn.head_dim
    assert (heads, d) == (12, 64)
    q, k, v = [data[key].double().reshape(N, heads, d).transpose(0, 1) for key in "qkv"]
    joined = data["joined"].view(N, heads, d)
    results = {}
    for i in [CORNER, CENTER]:
        rows = []
        for h in range(heads):
            scores = (k[h] @ q[h, i]) * attn.scale
            row = analyze(scores, v[h], joined[i, h])
            a, b = row["bright"], row["largest"]
            print(
                f"query {i:3} head {h:2}   top weight {a:4} ({row['weight'][a]:.7f})   top delta {b:4} ({row['weight'][b]:.7f})   ratio {row['ratio']:.4f}"
            )
            rows.append(row)
        results[str(i)] = rows
        overlap = sum(
            bool(set(row["weight_peaks"]) & set(row["effect_peaks"])) for row in rows
        )
        print("heads sharing at least one peak", overlap, "of", heads)
    print(
        "max abs reconstruction error",
        max(r["error"] for rows in results.values() for r in rows),
    )
    main_row = results["0"][0]
    a, b = main_row["bright"], main_row["largest"]
    patches = vit.embeddings.patch_embedding(pixels).flatten(2).transpose(1, 2)[0]
    assert torch.equal(patches[a], patches[b])
    assert not torch.equal(data["x"][a], data["x"][b])
    results["control"] = verify(attn, data, main_row)
    for key in ("weight_peaks", "effect_peaks"):
        peaks = main_row[key]
        print(key, peaks, "position ids", [position_ids[i] for i in peaks])
    results["control"]["position_ids"] = position_ids
    results["control"]["q"] = q[0, 0].tolist()
    results["control"]["kv"] = {
        str(i): {"k": k[0, i].tolist(), "v": v[0, i].tolist()} for i in [a, b, CENTER]
    }
    (folder / "attention.json").write_text(json.dumps(results, allow_nan=False), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.model_dir, args.out)
