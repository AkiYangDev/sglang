"""Trace one patch through the vision tower of SmolVLM. Python 3.12, CPU."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
SIDE, PATCH = 32, 16
SOURCE = 16 * SIDE + 16
TARGET = 0


def picture(name):
    img = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((80, 80, 431, 431), fill="blue" if name == "blue" else "red")
    if name == "spot":
        draw.rectangle((256, 256, 271, 271), fill="blue")
    return img


def compare(a, b):
    delta = (a - b).abs()
    rows = (delta != 0).any(-1).nonzero().flatten()
    return {
        "changed": len(rows),
        "corner_max": delta[TARGET].max().item(),
        "changed_ids": rows.tolist(),
    }


def run_vision(vit, pixels):
    layer = vit.encoder.layers[0]
    attn = layer.self_attn
    data = {}
    handles = []

    def keep(name, module, extract=lambda args, y: y):
        def hook(mod, args, out):
            data[name] = extract(args, out)[0].clone()

        handles.append(module.register_forward_hook(hook))

    keep(
        "patch",
        vit.embeddings.patch_embedding,
        lambda a, y: y.flatten(2).transpose(1, 2),
    )
    keep(
        "position_ids",
        vit.embeddings.position_embedding,
        lambda a, y: a[0].unsqueeze(-1),
    )
    keep("positions", vit.embeddings.position_embedding)
    keep("input", vit.embeddings)
    keep("norm1", layer.layer_norm1)
    for name in ("q", "k", "v"):
        keep(name, getattr(attn, name + "_proj"))
    keep("joined", attn.out_proj, lambda a, y: a[0])
    keep("attention", attn.out_proj)
    keep("residual1", layer.layer_norm2, lambda a, y: a[0])
    keep("norm2", layer.layer_norm2)
    keep("wide", layer.mlp.fc1)
    keep("gelu", layer.mlp.fc2, lambda a, y: a[0])
    keep("mlp", layer.mlp)
    for i, block in enumerate(vit.encoder.layers):
        keep(f"block{i + 1}", block)
    keep("output", vit.post_layernorm)
    try:
        output = vit(pixel_values=pixels).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(data["output"], output[0])
    assert torch.equal(data["input"], data["patch"] + data["positions"])
    assert torch.equal(data["residual1"], data["input"] + data["attention"])
    assert torch.equal(data["block1"], data["residual1"] + data["mlp"])
    assert torch.equal(data["patch"][0], data["patch"][1])
    assert torch.equal(data["patch"][0], data["patch"][2])
    return data


def inspect_heads(vit, d):
    """Recompute just the query at patch 0, using FP64 for the reference."""
    attn = vit.encoder.layers[0].self_attn

    def split(x):
        return x.double().view(SIDE**2, attn.num_heads, attn.head_dim).transpose(0, 1)

    q, k, v = (split(d[key]) for key in ("q", "k", "v"))
    scores = q[:, TARGET : TARGET + 1] @ k.transpose(1, 2) * attn.scale
    weights = scores.softmax(-1)
    joined = (weights @ v).reshape(-1)
    error = (joined - d["joined"][TARGET]).abs().max().item()
    torch.testing.assert_close(
        joined, d["joined"][TARGET].double(), rtol=1e-4, atol=2e-5
    )
    return dict(
        scores=scores[:, 0, SOURCE].tolist(),
        weights=weights[:, 0, SOURCE].tolist(),
        source_v=v[:, SOURCE, 0].tolist(),
        first_component=joined[:: attn.head_dim].tolist(),
        max_reconstruction_error=error,
    )


def replay(vit, orig, changed, mode):
    """Compare both inputs under an identical mask in both layers."""
    mask = torch.zeros(1, 1, SIDE**2, SIDE**2)
    if mode == "isolated":
        mask[0, 0, :, SOURCE] = -torch.inf
        mask[0, 0, SOURCE, SOURCE] = 0
    elif mode == "blocked":
        mask[0, 0, TARGET, SOURCE] = -torch.inf

    def step(x, i):
        return vit.encoder.layers[i](x.unsqueeze(0), attention_mask=mask)[0]

    a, b = step(orig["input"], 0), step(changed["input"], 0)
    c, d = step(a, 1), step(b, 1)
    if mode == "normal":
        for x, ref in [
            (a, orig["block1"]),
            (b, changed["block1"]),
            (c, orig["block2"]),
            (d, changed["block2"]),
        ]:
            assert torch.equal(x, ref)
    return {"block1": compare(a, b), "block2": compare(c, d)}


@torch.inference_mode()
def main(source, folder):
    torch.set_num_threads(6)
    folder.mkdir(exist_ok=True, parents=True)
    kw = {} if source else {"revision": REVISION}
    p = AutoProcessor.from_pretrained(source or REPO, use_fast=False, **kw)
    p.image_processor.do_image_splitting = False
    p.image_processor.size = {"longest_edge": 512}
    vit = (
        AutoModelForImageTextToText.from_pretrained(
            source or REPO, dtype=torch.float32, attn_implementation="eager", **kw
        )
        .eval()
        .model.vision_model
    )
    states, info = {}, {}
    for name in ["red", "spot", "blue"]:
        im = picture(name)
        im.save(folder / (name + ".png"))
        x = p.image_processor(images=[[im]], return_tensors="pt")["pixel_values"][0]
        assert x.shape == (1, 3, 512, 512)
        d = run_vision(vit, x)
        info[name] = {
            "heads": inspect_heads(vit, d),
            "samples": {k: v[[0, 1, 2, SOURCE], :4].tolist() for k, v in d.items()},
        }
        states[name] = d
    print("position IDs (row 0):", states["red"]["position_ids"][:32, 0].tolist())
    info["shapes"] = {k: list(v.shape) for k, v in states["red"].items()}
    for name in ["spot", "blue"]:
        info["vs_" + name] = {
            k: compare(x, states[name][k]) for k, x in states["red"].items()
        }
    assert info["vs_spot"]["input"]["changed_ids"] == [SOURCE]
    print(
        "stage            shape       changed rows:    spot  blue    spot corner max |delta|"
    )
    for key, (a, b) in info["shapes"].items():
        u, v = info["vs_spot"][key], info["vs_blue"][key]
        print(
            f"{key:16s} {a:4} x {b:<4}                   {u['changed']:4}  {v['changed']:4}   {u['corner_max']:.9g}"
        )
    for tag in ("normal", "blocked", "isolated"):
        result = replay(vit, states["red"], states["spot"], tag)
        info[tag] = result
        for k, y in result.items():
            print(
                tag, k, "changed:", y["changed"], "corner max |delta|:", y["corner_max"]
            )
    assert info["normal"]["block1"]["corner_max"] > 0
    assert info["blocked"]["block1"]["corner_max"] == 0
    assert info["blocked"]["block2"]["corner_max"] > 0
    for r in info["isolated"].values():
        assert r["changed_ids"] == [SOURCE]
    for key in ("red", "spot"):
        h = info[key]["heads"]
        print(
            key,
            "head 2, source score, weight, V[0], output[0]:",
            *(h[k][2] for k in ("scores", "weights", "source_v", "first_component")),
        )
        print("FP64 reference vs FP32, max |delta|:", h["max_reconstruction_error"])
    (folder / "vit.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    main(args.model_dir, args.out)
