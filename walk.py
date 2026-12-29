"""Trace a tiny multimodal model. Run with Python 3.12 on CPU."""
import argparse
import json
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


def card(color, shape):
    image = Image.new("RGB", (512, 512), "white")
    pen = ImageDraw.Draw(image)
    if shape == "circle":
        pen.ellipse((80, 80, 431, 431), fill=color)
    else:
        pen.rectangle((48, 144, 463, 367), fill=color)
    return image


def changed_rows(a, b):
    return (a != b).any(dim=-1).nonzero().flatten().tolist()


@torch.inference_mode()
def run(source, folder):
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(6)
    cfg = {} if source else {"revision": REVISION}
    proc = AutoProcessor.from_pretrained(source or MODEL, use_fast=False, **cfg)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    lm = AutoModelForImageTextToText.from_pretrained(
        source or MODEL, dtype=torch.float32, attn_implementation="eager", **cfg
    ).eval()
    print(f"{MODEL}  CPU FP32  torch {torch.__version__}  transformers {transformers.__version__}")
    print("One 512 x 512 image, no tiling, greedy decoding")
    tok = proc.tokenizer
    record = {}
    states = {}
    net = lm.model

    def save(name, x):
        states.setdefault(name, x[0].clone())

    def capture_input(module, args, kwargs):
        save("input", kwargs["inputs_embeds"])

    def capture_block(module, args, output):
        save("block1", output[0] if isinstance(output, tuple) else output)

    net.vision_model.embeddings.register_forward_hook(lambda m, a, y: save("patch", y))
    net.connector.register_forward_pre_hook(lambda m, a: save("vision", a[0]))
    net.connector.modality_projection.register_forward_hook(lambda m, a, y: save("group", a[0]))
    net.connector.register_forward_hook(lambda m, a, y: save("image", y))
    net.text_model.register_forward_pre_hook(capture_input, with_kwargs=True)
    net.text_model.layers[0].register_forward_hook(capture_block)
    net.text_model.register_forward_hook(lambda m, a, y: save("final", y.last_hidden_state))
    runs = {}
    for label, color, shape, word in [
        ("A", "red", "circle", "color"),
        ("B", "red", "circle", "shape"),
        ("C", "blue", "circle", "color"),
        ("D", "blue", "circle", "shape"),
        ("E", "red", "rectangle", "shape"),
    ]:
        states = {}
        img = card(color, shape)
        img.save(folder / f"{color}-{shape}.png")
        question = f"What is the {word} of the object? Answer in one word."
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        batch = proc(text=text, images=[img], return_tensors="pt")
        ids = batch.input_ids[0]
        pos = (ids == lm.config.image_token_id).nonzero().flatten()
        output = lm.generate(**batch, do_sample=False, max_new_tokens=12,
                             return_dict_in_generate=True, output_logits=True)
        chosen = output.sequences[0, len(ids):].tolist()
        parts = [tok.decode([j]) for j in chosen]
        assert torch.equal(states["input"][pos], states["image"])
        shapes = {k:list(v.shape) for k, v in states.items()}
        if label == "A":
            print("Shapes:", " -> ".join(f"{k} {a}x{b}" for k, (a, b) in shapes.items()))
            print(f"Image rows {pos[0]}..{pos[-1]}, final input token {tok.decode([int(ids[-1])])!r}")
        print(f"{label} {color:4} {shape:9} {word}  {chosen}  {parts!r}")
        record[label] = dict(text=text, ids=ids.tolist(), pieces=[tok.decode([i]) for i in ids.tolist()],
                             shapes=shapes, image_rows=pos.tolist(), answer_ids=chosen, answer_parts=parts,
                             last_row={k:states[k][-1, :5].tolist() for k in ("input","block1","final")},
                             scores={str(i):round(float(output.logits[0][0, i]),5)
                                     for i in [3950, 23924, 10062, 37087]})
        assert output.logits[0][0].argmax().item() == chosen[0]
        runs[label] = states
    for left, right in ("AB", "AC", "CD", "BD", "BE"):
        diff = {k: changed_rows(x, runs[right][k]) for k,x in runs[left].items()}
        record[left+right] = diff
        print(left, "vs", right, "  ".join(f"{k} {len(rows)}" for k,rows in diff.items()))
    for key in ("AB","AC"):
        print(key, "input row IDs:", record[key]["input"])
        print(key, "first block row IDs:", record[key]["block1"])
    (folder/"trace.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="Optional local copy of the pinned model")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    run(args.model_dir, args.out)
