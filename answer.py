"""Track the fourth generated token and replace selected KV rows at decode time."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache
from transformers.models.llama import modeling_llama as llama

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


@torch.inference_mode()
def run(source, folder):
    folder.mkdir(exist_ok=True, parents=True)
    cfg = {} if source else {"revision": REV}
    torch.set_num_threads(5)
    p = AutoProcessor.from_pretrained(source or MODEL, use_fast=False, **cfg)
    p.image_processor.do_image_splitting = False
    p.image_processor.size = {"longest_edge": 512}
    m = AutoModelForImageTextToText.from_pretrained(
        source or MODEL, dtype=torch.float32, attn_implementation="eager", **cfg
    ).eval()
    print(MODEL, torch.__version__, transformers.__version__)
    tok = p.tokenizer
    words = [" red", " blue", " a", " circle", " The", " object", " is"]
    ids = [tok.encode(w, add_special_tokens=False) for w in words]
    assert all(len(i) == 1 for i in ids)
    ids = [i[0] for i in ids]

    def scores(z):
        z = z.flatten()
        probs = z.softmax(-1)
        top = z.topk(4).indices.tolist()

        def show(i):
            return {
                "id": i,
                "text": tok.decode([i]),
                "logit": z[i].item(),
                "p": probs[i].item(),
            }

        return {
            "top": [show(i) for i in top],
            "candidates": [show(i) for i in ids],
            "partition": z.logsumexp(-1).item(),
            "vocab": z.numel(),
        }

    traces, snapshots, hidden, attn = {}, {}, {}, {}
    original = llama.eager_attention_forward

    controls = {}

    def run_case(name, color, word):
        def trace_attention(module, query, key, value, *args, **kwargs):
            output, weights = original(module, query, key, value, *args, **kwargs)
            w = weights[0, :, -1]
            visual = w[:, image_idx]
            vs = llama.repeat_kv(value, module.num_key_value_groups)[0]
            # Read only the current query, keeping the original whole-sequence normalization.
            part = (visual.unsqueeze(1) @ vs[:, image_idx])[:, 0]
            full = (w.unsqueeze(1) @ vs)[:, 0]
            torch.testing.assert_close(full, output[0, -1], rtol=1e-4, atol=1e-5)
            attn[name].append((query[0, :, -1].clone(), part.clone(), full.clone()))
            heads.append(
                {
                    "image_mass": visual.sum(-1).tolist(),
                    "value_image": part[:, 0].tolist(),
                    "value_all": full[:, 0].tolist(),
                }
            )
            return output, weights

        im = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(im).ellipse((80, 80, 431, 431), fill=color)
        im.save(folder / (color + ".png"))
        question = f"What {word} is the object?"
        msg = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        prompt = p.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        b = p(text=prompt, images=[im], return_tensors="pt")
        prompt_ids = b.input_ids[0]
        image_idx = (prompt_ids == m.config.image_token_id).nonzero().flatten()
        assert image_idx.numel() == 64
        model_calls = []

        def count_forward(module, args, kwargs):
            model_calls.append(
                (kwargs["input_ids"].shape[1], kwargs.get("pixel_values") is not None)
            )

        generation = m.register_forward_pre_hook(count_forward, with_kwargs=True)
        expected = m.generate(**b, do_sample=False, max_new_tokens=10)[
            0, len(prompt_ids) :
        ].tolist()
        generation.remove()
        assert model_calls == [(len(prompt_ids), True)] + [(1, False)] * (
            len(expected) - 1
        )
        seq, steps, calls, heads, attn[name] = [], [], [], [], []
        hook = m.model.vision_model.register_forward_hook(
            lambda *_: calls.append(len(seq) + 1)
        )
        cache = None
        for j in range(len(expected)):
            if j == 0:
                out = m(**b, use_cache=True)
            else:
                kwargs = {
                    "input_ids": torch.tensor([[seq[-1]]]),
                    "past_key_values": cache,
                    "use_cache": True,
                }
                if j == 3:
                    assert seq == ids[4:]
                    snapshots[name] = tuple(
                        (k.clone(), v.clone()) for k, v in cache.to_legacy_cache()
                    )
                    with patch.object(
                        llama, "eager_attention_forward", trace_attention
                    ):
                        out = m(**kwargs, output_hidden_states=True)
                    hidden[name] = torch.stack(
                        [x[0, -1].clone() for x in out.hidden_states]
                    )
                    torch.testing.assert_close(
                        m.lm_head(hidden[name][-1]), out.logits[0, -1]
                    )
                else:
                    out = m(**kwargs)
            cache = out.past_key_values
            record = scores(out.logits[0, -1])
            record.update(
                length=int(cache.get_seq_length()), input=seq[-1] if j else None
            )
            steps.append(record)
            seq.append(record["top"][0]["id"])

        hook.remove()
        assert seq == expected and calls == [1] and len(heads) == 30
        # Independent control: recompute the prompt and response prefix together, with no KV reuse.
        replay = dict(b)
        replay["input_ids"] = torch.cat((b.input_ids, torch.tensor([seq[:3]])), dim=1)
        replay["attention_mask"] = torch.ones_like(replay["input_ids"])
        z = m(**replay, use_cache=False).logits[0, -1]
        assert z.argmax().item() == seq[3]

        # Perturb only the current query. Old text KVs may already contain image information.
        def hide_image(module, query, key, value, attention_mask, **kwargs):
            assert query.shape[-2] == 1 and key.shape[-2] == len(prompt_ids) + 3
            bias = (
                torch.zeros(1, 1, 1, key.shape[-2])
                if attention_mask is None
                else attention_mask.clone()
            )
            bias[..., image_idx] = -torch.inf
            ans, w = original(module, query, key, value, bias, **kwargs)
            assert w[..., image_idx].count_nonzero() == 0
            return ans, w

        with patch.object(llama, "eager_attention_forward", hide_image):
            masked = m(
                input_ids=torch.tensor([[ids[-1]]]),
                past_key_values=DynamicCache.from_legacy_cache(snapshots[name]),
                use_cache=True,
            )
        direct_off = scores(masked.logits[0, -1])
        # Keep the same three-token prefix even if the masked model would choose another one.
        blocked_layers = []

        def block_text_reads(module, query, key, value, attention_mask, **kwargs):
            assert attention_mask is not None
            start = int(image_idx[-1]) + 1
            bias = attention_mask.clone()
            bias[..., start:, image_idx] = -torch.inf
            ans, w = original(module, query, key, value, bias, **kwargs)
            assert w[..., start:, image_idx].count_nonzero() == 0
            blocked_layers.append(module.layer_idx)
            return ans, w

        with patch.object(llama, "eager_attention_forward", block_text_reads):
            controls[name] = m(**replay, use_cache=False).logits[0, -1].clone()
        assert blocked_layers == list(range(30))
        print("blocked", name, scores(controls[name])["top"][:2])

        print(
            "mask",
            name,
            direct_off["top"][0]["text"],
            [round(x["logit"], 3) for x in direct_off["candidates"][:3]],
        )
        assert m.lm_head.bias is None
        dot = (m.lm_head.weight[ids[:3]] * hidden[name][-1]).sum(-1)
        torch.testing.assert_close(
            dot, torch.tensor([x["logit"] for x in steps[3]["candidates"][:3]])
        )
        traces[name] = {
            "direct_off": direct_off,
            "blocked": scores(controls[name]),
            "generate_calls": model_calls,
            "dot": dot.tolist(),
            "color": color,
            "question": question,
            "prompt": prompt,
            "ids": prompt_ids.tolist(),
            "image": image_idx.tolist(),
            "steps": steps,
            "output": seq,
            "heads": heads,
            "calls": calls,
            "no_cache": scores(z),
            "answer": tok.decode(seq),
        }
        print(
            name,
            len(prompt_ids),
            image_idx[[0, -1]].tolist(),
            tok.decode(seq),
            seq,
            [round(x["logit"], 4) for x in steps[3]["candidates"][:3]],
            flush=True,
        )

    for name, color, word in [
        ("A", "red", "color"),
        ("B", "blue", "color"),
        ("C", "red", "shape"),
        ("D", "blue", "shape"),
    ]:
        run_case(name, color, word)

    # Snapshot is after " object" and before feeding " is". Change no prompt or position.
    assert all(
        t["image"] == traces["A"]["image"] and t["output"][:3] == ids[4:]
        for t in traces.values()
    )
    assert (
        traces["A"]["ids"] == traces["B"]["ids"]
        and traces["C"]["ids"] == traces["D"]["ids"]
    )
    assert torch.equal(controls["A"], controls["B"])
    assert torch.equal(controls["C"], controls["D"])
    mask = torch.zeros(len(traces["A"]["ids"]) + 2, dtype=torch.bool)
    mask[traces["A"]["image"]] = True
    results = {}
    for left, right in [
        ("A", "B"),
        ("B", "A"),
        ("A", "C"),
        ("C", "A"),
        ("C", "D"),
        ("D", "C"),
    ]:
        a, b = snapshots[left], snapshots[right]

        def rms(x, y):
            return (x - y).square().mean().sqrt().item()

        def changed(x, y):
            return ((x != y).any(dim=(0, 1, 3))).nonzero().flatten().tolist()

        rows = [
            {"keys": changed(x[0], y[0]), "values": changed(x[1], y[1])}
            for x, y in zip(a, b)
        ]
        tests = {}
        for label, sel in [
            ("base", mask & False),
            ("image", mask),
            ("rest", ~mask),
            ("all", mask | True),
        ]:
            merged = tuple(
                tuple(torch.where(sel[None, None, :, None], v, u) for u, v in zip(x, y))
                for x, y in zip(a, b)
            )
            kv = DynamicCache.from_legacy_cache(merged)
            z = m(
                input_ids=torch.tensor([[ids[-1]]]), past_key_values=kv, use_cache=True
            ).logits[0, -1]
            tests[label] = scores(z)
        assert tests["base"]["top"] == traces[left]["steps"][3]["top"]
        assert tests["all"]["top"] == traces[right]["steps"][3]["top"]
        results[left + right] = {
            "kv": rows,
            "trials": tests,
            "hidden_rms": [rms(x, y) for x, y in zip(hidden[left], hidden[right])],
            "attention_rms": [
                [rms(u, v) for u, v in zip(x, y)]
                for x, y in zip(attn[left], attn[right])
            ],
        }
        print(
            left + right,
            [
                (
                    k,
                    z["top"][0]["text"],
                    round(z["candidates"][0]["logit"] - z["candidates"][1]["logit"], 3),
                )
                for k, z in tests.items()
            ],
        )
    (folder / "results.json").write_text(
        json.dumps({"traces": traces, "comparisons": results}, indent=1)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--out", default="results", type=Path)
    opt = ap.parse_args()
    run(opt.model_dir, opt.out)
