"""Compare image routes. Only SmolVLM uses pretrained weights."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Blip2Config,
    Blip2ForConditionalGeneration,
    ChameleonConfig,
    ChameleonModel,
    MllamaConfig,
    MllamaModel,
)

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
TEXT = [10, 11, 12, 13, 14, 15]
IMAGE = 3
BASE = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
}
LANG = {
    **BASE,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def card(color):
    im = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(im).ellipse((80, 80, 431, 431), fill=color)
    return im


def reduced(color):
    im = card(color).resize((32, 32), Image.Resampling.BILINEAR)
    return (
        torch.tensor(list(im.getdata()), dtype=torch.float32)
        .view(1, 32, 32, 3)
        .permute(0, 3, 1, 2)
        / 127.5
        - 1
    )


def rows(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert a.ndim == 2 and a.shape == b.shape, a.shape
    return (a != b).any(-1).nonzero().flatten().tolist()


def all_images(args, kw, out):
    # Mllama folds images into the leading dimension of K and V.
    return out.reshape(1, -1, out.shape[-1])


def trace(module, state, name, extract=lambda args, kw, out: out):
    def save(_, args, kw, out):
        state[name] = extract(args, kw, out)[0].clone()

    module.register_forward_hook(save, with_kwargs=True)


def first(args, kw, out):
    return args[0]


def hidden(args, kw, out):
    return out if isinstance(out, torch.Tensor) else out[0]


def compare(state, forward):
    runs = []
    for c in ["red", "blue"]:
        state.clear()
        forward(c)
        runs.append(state.copy())
    a, b = runs
    result = {
        n: {"shape": list(x.shape), "changed": rows(x, b[n])} for n, x in a.items()
    }
    print(" ".join(f"{n}={v['shape']}/{len(v['changed'])}" for n, v in result.items()))
    return result


def blip(encdec):
    lang = (
        {
            "model_type": "t5",
            "vocab_size": 128,
            "num_heads": 4,
            "num_layers": 2,
            "num_decoder_layers": 2,
            "d_model": 32,
            "d_ff": 64,
            "d_kv": 8,
            "decoder_start_token_id": 0,
            "eos_token_id": 2,
            "pad_token_id": 0,
        }
        if encdec
        else {
            **BASE,
            "model_type": "opt",
            "vocab_size": 128,
            "ffn_dim": 64,
            "word_embed_proj_dim": 32,
            "pad_token_id": 0,
        }
    )
    cfg = Blip2Config(
        vision_config={
            **BASE,
            "image_size": 32,
            "patch_size": 8,
            "initializer_range": 0.02,
        },
        qformer_config={**BASE, "vocab_size": 128},
        text_config=lang,
        num_query_tokens=4,
        image_token_index=IMAGE,
    )
    model = Blip2ForConditionalGeneration(cfg).eval()
    model.query_tokens.normal_(0, 0.02)
    state = {}
    trace(model.vision_model, state, "vision", hidden)
    trace(model.qformer, state, "query_in", lambda a, k, y: k["query_embeds"])
    trace(model.qformer, state, "query_out", hidden)
    trace(model.language_projection, state, "projected")
    trace(model.language_model, state, "input", lambda a, k, y: k["inputs_embeds"])
    if encdec:
        trace(model.language_model.encoder, state, "source", hidden)
        trace(
            model.language_model.decoder,
            state,
            "answer_in",
            lambda a, k, y: model.language_model.shared(k["input_ids"]),
        )
        trace(model.language_model.decoder, state, "answer_out", hidden)
    else:
        trace(model.language_model.model.decoder.layers[0], state, "block0", hidden)

    def forward(c):
        kw = {"decoder_input_ids": torch.tensor([[0]])} if encdec else {}
        model(
            pixel_values=reduced(c), input_ids=torch.tensor([[IMAGE] * 4 + TEXT]), **kw
        )
        assert torch.equal(state["projected"], state["input"][:4])

    return compare(state, forward)


def mllama():
    cfg = MllamaConfig(
        text_config={
            **LANG,
            "num_hidden_layers": 3,
            "cross_attention_layers": [1],
            "rope_scaling": {"rope_type": "default"},
        },
        vision_config={
            **BASE,
            "image_size": 32,
            "patch_size": 8,
            "num_global_layers": 1,
            "vision_output_dim": 64,
            "intermediate_layers_indices": [0],
            "max_num_tiles": 1,
            "supported_aspect_ratios": [[1, 1]],
        },
        image_token_index=IMAGE,
    )
    model = MllamaModel(cfg).eval()
    state = {}
    layers = model.language_model.layers
    trace(layers[0], state, "input", first)
    trace(layers[0], state, "self0", hidden)
    trace(layers[1].cross_attn.q_proj, state, "query")
    trace(layers[1].cross_attn.k_proj, state, "key", all_images)
    trace(layers[1].cross_attn.v_proj, state, "value", all_images)
    trace(layers[1], state, "cross1", hidden)
    trace(layers[2], state, "self2", hidden)

    def forward(c, allow=True):
        model(
            input_ids=torch.tensor([[IMAGE] + TEXT]),
            pixel_values=reduced(c)[:, None, None],
            aspect_ratio_ids=torch.ones(1, 1, dtype=torch.long),
            aspect_ratio_mask=torch.ones(1, 1, 1, dtype=torch.long),
            cross_attention_mask=torch.full((1, 7, 1, 1), int(allow), dtype=torch.long),
            use_cache=False,
        )

    print("initial gate", float(layers[1].cross_attn_attn_gate))
    init = compare(state, forward)
    layers[1].cross_attn_attn_gate.fill_(1)
    print("attention gate parameter set to 1")
    opened = compare(state, forward)
    print("all zero mask, diagnostic only")
    blocked = compare(state, lambda c: forward(c, False))

    def pair(c, visible):
        pixels = torch.cat((reduced("red"), reduced(c)), dim=0)[None, :, None]
        mask = torch.ones(1, 8, 2, 1, dtype=torch.long)
        mask[:, :, 1] = int(visible)
        model(
            input_ids=torch.tensor([[IMAGE, IMAGE] + TEXT]),
            pixel_values=pixels,
            aspect_ratio_ids=torch.ones(1, 2, dtype=torch.long),
            aspect_ratio_mask=torch.ones(1, 2, 1, dtype=torch.long),
            cross_attention_mask=mask,
            use_cache=False,
        )

    print("second image hidden")
    second_off = compare(state, lambda c: pair(c, False))
    print("second image visible")
    second_on = compare(state, lambda c: pair(c, True))
    assert (
        not second_off["cross1"]["changed"] and len(second_on["cross1"]["changed"]) == 8
    )
    for probe in [second_off, second_on]:
        for kind in ["key", "value"]:
            assert probe[kind]["changed"] == list(range(17, 34))
    assert not init["cross1"]["changed"] and len(opened["cross1"]["changed"]) == 7
    return {
        "initial": init,
        "open": opened,
        "all_zero": blocked,
        "second_off": second_off,
        "second_on": second_on,
    }


def chameleon():
    vocab = {"<image>": IMAGE}
    for i in range(64):
        name = "".join(chr(ord("A") + int(ch)) for ch in str(i))
        vocab["IMGIMG" + name + "Z"] = 32 + i
    cfg = ChameleonConfig(
        **LANG,
        vocabulary_map=vocab,
        vq_config={
            "base_channels": 32,
            "channel_multiplier": [1, 1, 1, 1],
            "num_res_blocks": 1,
            "attn_resolutions": [],
            "resolution": 32,
            "embed_dim": 32,
            "latent_channels": 32,
            "num_embeddings": 64,
        },
    )
    model = ChameleonModel(cfg).eval()
    state = {}
    trace(model.layers[0], state, "input", first)
    trace(model.layers[0], state, "block0", hidden)
    tokens = {}

    def forward(c):
        pixels = reduced(c)
        codes = model.get_image_tokens(pixels)
        assert codes.shape == (1, 16)
        state["image_ids"] = codes[0, :, None]
        model(
            input_ids=torch.tensor([[IMAGE] * 16 + TEXT]),
            pixel_values=pixels,
            use_cache=False,
        )
        assert torch.equal(state["input"][:16], model.get_input_embeddings()(codes)[0])
        tokens[c] = codes[0].tolist()
        print(c, "codes", tokens[c])

    return {"changes": compare(state, forward), "ids": tokens}


def smol(source):
    opts = {} if source else {"revision": REV}
    proc = AutoProcessor.from_pretrained(source or REPO, use_fast=False, **opts)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    lm = AutoModelForImageTextToText.from_pretrained(
        source or REPO, dtype=torch.float32, attn_implementation="eager", **opts
    ).eval()
    net = lm.model
    state = {}
    trace(net.connector, state, "vision", first)
    trace(net.connector, state, "projected")
    trace(net.text_model, state, "input", lambda a, k, y: k["inputs_embeds"])
    for i in range(2):
        trace(net.text_model.layers[i], state, f"block{i}", hidden)
    results = {}
    previous = {}
    for c, word in [("red", "color"), ("blue", "color"), ("red", "shape")]:
        question = f"What is the {word} of the object? Answer in one word."
        message = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        prompt = proc.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True
        )
        batch = proc(text=prompt, images=[card(c)], return_tensors="pt")
        pos = (batch.input_ids[0] == lm.config.image_token_id).nonzero().flatten()
        state.clear()
        scores = lm(**batch, use_cache=False).logits[0, -1]
        assert torch.equal(state["input"][pos], state["projected"])
        if not previous:
            previous = state.copy()
        diffs = {
            n: {"shape": list(x.shape), "changed": rows(x, previous[n])}
            for n, x in state.items()
        }
        token = int(scores.argmax())
        results[c + "_" + word] = {
            "prompt": prompt,
            "ids": batch.input_ids[0].tolist(),
            "image_rows": pos.tolist(),
            "id": token,
            "piece": proc.tokenizer.decode([token]),
            "vs_red_color": diffs,
        }
        print(
            c,
            word,
            repr(results[c + "_" + word]["piece"]),
            {n: len(v["changed"]) for n, v in diffs.items()},
        )
    return results


@torch.inference_mode()
def main(folder, source, skip):
    torch.set_num_threads(4)
    folder.mkdir(exist_ok=True, parents=True)
    for c in ("red", "blue"):
        card(c).save(folder / (c + ".png"))
    results = {}
    for name, test in [
        ("OPT", lambda: blip(False)),
        ("T5", lambda: blip(True)),
        ("Mllama", mllama),
        ("Chameleon", chameleon),
    ]:
        print(name)
        torch.manual_seed(42)
        results[name] = test()
    if not skip:
        results["SmolVLM"] = smol(source)
    (folder / "routes.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), "utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--tiny-only", action="store_true")
    opts = p.parse_args()
    main(opts.out, opts.model_dir, opts.tiny_only)
