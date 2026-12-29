"""Trace SmolVLM's connector, inspect one projection and compare two groupings."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
CENTER = 528
WIDTH = 768
GROUP = 36
GRID = 32


def draw(name):
    im = Image.new("RGB", (512, 512), "white")
    pen = ImageDraw.Draw(im)
    if name in ["red", "spot", "blue"]:
        pen.ellipse((80, 80, 431, 431), fill="blue" if name == "blue" else "red")
        if name == "spot":
            pen.rectangle((256, 256, 271, 271), fill="blue")
    else:
        colors = ["red", "blue"] if name == "rb" else ["blue", "red"]
        for x, color in zip([128, 384], colors):
            pen.ellipse((x - 96, 160, x + 95, 351), fill=color)
    return im


def changed(a, b):
    return (a != b).any(dim=-1).nonzero().flatten().tolist()


def inputs(proc, im, question):
    message = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    prompt = proc.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True
    )
    return proc(text=prompt, images=[im], return_tensors="pt")


def observe(lm, batch):
    data = {}

    def keep(name, x):
        data[name] = x[0]

    net = lm.model
    handles = [
        net.vision_model.embeddings.register_forward_hook(
            lambda m, a, y: keep("patch", y)
        ),
        net.connector.register_forward_pre_hook(lambda m, a: keep("vision", a[0])),
        net.connector.modality_projection.register_forward_pre_hook(
            lambda m, a: keep("packed", a[0])
        ),
        net.connector.register_forward_hook(lambda m, a, y: keep("projected", y)),
        net.text_model.register_forward_pre_hook(
            lambda m, a, k: keep("input", k["inputs_embeds"]), with_kwargs=True
        ),
    ]
    try:
        logits = lm(**batch, use_cache=False).logits[0, -1]
    finally:
        for handle in handles:
            handle.remove()
    positions = (batch.input_ids[0] == lm.config.image_token_id).nonzero().flatten()
    assert torch.equal(data["input"][positions], data["projected"])
    return data, logits, positions


def test_grouping(lm, proc, batch, state, logits):
    flat = state["vision"].reshape(1, 64, -1)
    wrong = lm.model.connector.modality_projection(flat)
    correct = state["projected"][None]

    def score(features):
        return lm(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            image_hidden_states=features,
            use_cache=False,
        ).logits[0, -1]

    assert torch.equal(score(correct), logits)

    def describe(t):
        idx = int(t.argmax())
        return {
            "id": idx,
            "piece": proc.tokenizer.decode([idx]),
            "score": float(t[idx]),
        }

    other = score(wrong)
    return {
        "normal": describe(logits),
        "strip": describe(other),
        "changed": changed(correct[0], wrong[0]),
        "logit_max_abs": float((other - logits).abs().max()),
    }


def inspect_connector(net, red, spot, positions):
    connector = net.connector
    projection = connector.modality_projection.proj
    assert projection.bias is None
    w = projection.weight.double()
    assert w.shape == (576, 16 * WIDTH) and connector.scale_factor == 4
    x = red["vision"]
    packed = red["packed"]
    output = red["projected"]
    ids = torch.arange(GRID**2).view(GRID, GRID)
    order = torch.stack(
        [
            ids[y : y + 4, x0 : x0 + 4].flatten()
            for y in range(0, GRID, 4)
            for x0 in range(0, GRID, 4)
        ]
    )
    assert torch.equal(packed.view(64, 16, WIDTH), x[order])
    recovered = torch.empty_like(x)
    recovered[order] = packed.view(64, 16, WIDTH)
    assert torch.equal(x, recovered)
    tags = torch.arange(GRID**2).view(1, -1, 1)
    assert torch.equal(order, connector.pixel_shuffle(tags, connector.scale_factor)[0])
    print("group 36", order[GROUP].tolist(), "input row", int(positions[GROUP]))
    parts = (packed.double() * w[0]).view(64, 16, WIDTH).sum(-1)
    reconstructed = packed.double() @ w.T
    err = (reconstructed - output.double()).abs().max().item()
    torch.testing.assert_close(parts.sum(-1), reconstructed[:, 0], rtol=0, atol=1e-10)
    torch.testing.assert_close(reconstructed, output.double(), rtol=1e-4, atol=2e-5)
    print("max abs projection error", err)
    print(
        "y[36,0] actual", float(output[GROUP, 0]), "expected", float(parts[GROUP].sum())
    )
    print("partial sums", [round(v, 7) for v in parts[GROUP].tolist()])
    changes = {key: changed(t, spot[key]) for key, t in red.items()}
    assert changes["patch"] == [CENTER]
    print("pixel edit", {k: len(v) for k, v in changes.items()})
    diff = (spot["projected"] - output).norm(dim=-1)
    tests = {}
    for patch in [CENTER, CENTER + 1, CENTER + 4]:
        group, slot = (order == patch).nonzero()[0].tolist()
        other = x.clone()
        other[patch, 0] += 1
        actual_step = (other[patch, 0].double() - x[patch, 0].double()).item()
        new = connector(other[None])[0]
        assert changed(output, new) == [group]
        measured = new[group].double() - output[group].double()
        prediction = w[:, slot * WIDTH] * actual_step
        torch.testing.assert_close(measured, prediction, atol=2e-5, rtol=1e-4)
        print(
            f"feature edit {patch} -> group {group}, slot {slot}, first delta {measured[0].item():.9f}, weight {w[0, slot * WIDTH].item():.9f}"
        )
        tests[patch] = {
            "group": group,
            "slot": slot,
            "step": actual_step,
            "first_delta": measured[0].item(),
            "delta_l2": measured.norm().item(),
            "max_error": (measured - prediction).abs().max().item(),
        }
    return {
        "order": order.tolist(),
        "parts": parts.tolist(),
        "first_output": output[:, 0].tolist(),
        "first_input": x[:, 0].tolist(),
        "coefficients": w[0, ::WIDTH].tolist(),
        "positions": positions.tolist(),
        "patch528": x[CENTER, :4].tolist(),
        "first_weights": w[0, :4].tolist(),
        "check_error": err,
        "shapes": {k: list(t.shape) for k, t in red.items()},
        "pixel_changed": changes,
        "pixel_delta_l2": diff.tolist(),
        "feature_tests": tests,
        "strides": {k: list(t.stride()) for k, t in red.items()},
        "same_storage": x.untyped_storage().data_ptr()
        == packed.untyped_storage().data_ptr(),
    }


@torch.inference_mode()
def run(source, folder):
    torch.set_num_threads(6)
    folder.mkdir(parents=True, exist_ok=True)
    kw = {} if source else {"revision": REVISION}
    proc = AutoProcessor.from_pretrained(source or REPO, use_fast=False, **kw)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    lm = AutoModelForImageTextToText.from_pretrained(
        source or REPO, dtype=torch.float32, attn_implementation="eager", **kw
    ).eval()
    states = {}
    results = {}
    question = "What is the color of the object? Answer in one word."
    cases = [(name, "color", question) for name in ["red", "spot", "blue"]]
    for name in ["rb", "br"]:
        for side in ["left", "right"]:
            cases.append(
                (
                    name,
                    side,
                    f"What color is the circle on the {side}? Answer in one word.",
                )
            )
    for name, kind, q in cases:
        im = draw(name)
        im.save(folder / f"{name}.png")
        batch = inputs(proc, im, q)
        state, logits, pos = observe(lm, batch)
        states[name] = state
        check = test_grouping(lm, proc, batch, state, logits)
        check.update(
            question=q, positions=pos.tolist(), prompt_tokens=batch.input_ids.shape[1]
        )
        results[name + "_" + kind] = check
        print(
            name,
            kind,
            "top1:",
            repr(check["normal"]["piece"]),
            "strip:",
            repr(check["strip"]["piece"]),
            "rows:",
            len(check["changed"]),
        )
    red = states["red"]
    print("shapes", [(k, list(v.shape)) for k, v in red.items()])
    results["trace"] = inspect_connector(
        lm.model, red, states["spot"], torch.tensor(results["red_color"]["positions"])
    )
    (folder / "connector.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), "utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.model_dir, args.out)
