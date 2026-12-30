"""One-token multiple-choice distribution diagnostic, separate from the long-answer benchmark."""

import random, math, requests, hashlib, json
from tokenizers import Tokenizer
from repeat import flush
from pathlib import Path


def run(folder):
    import os

    tk = Tokenizer.from_file(str(Path(os.environ["MODEL_PATH"]) / "tokenizer.json"))
    labels = "ABCD"
    label_ids = [tk.encode(c, add_special_tokens=False).ids for c in labels]
    assert all(len(ids) == 1 for ids in label_ids)
    label_ids = [ids[0] for ids in label_ids]
    rows = list(
        map(
            json.loads,
            Path(__file__).with_name("diamond-private.jsonl").read_text().splitlines(),
        )
    )
    assert len(rows) == 198
    rng = random.Random(42)

    def clean(text):
        return text.strip().replace(" [title]", ". ").replace("  ", " ")

    prompts = []
    for item in rows:
        choices = [clean(item[f"Incorrect Answer {j}"]) for j in (1, 2, 3)] + [
            clean(item["Correct Answer"])
        ]
        rng.shuffle(choices)
        gold = choices.index(clean(item["Correct Answer"]))
        prompt = (
            "Select the correct answer. Respond with A, B, C, or D only.\n"
            + item["Question"].strip()
            + "\n"
            + "\n".join(c + ". " + option for c, option in zip(labels, choices))
            + "\nAnswer:"
        )
        prompts.append((prompt, gold))
    flush()
    correct = 0
    with (folder / "choices.jsonl").open("x") as dst:
        for i in range(0, len(prompts), 16):
            part = prompts[i : i + 16]
            r = requests.post(
                "http://127.0.0.1:30168/generate",
                json=dict(
                    text=[p for p, g in part],
                    sampling_params=dict(
                        temperature=0, max_new_tokens=1, ignore_eos=True
                    ),
                    return_logprob=True,
                    logprob_start_len=-1,
                    token_ids_logprob=label_ids,
                    stream=False,
                ),
                timeout=150,
            )
            r.raise_for_status()
            data = r.json()
            assert len(data) == len(part)
            for (p, g), resp in zip(part, data):
                m = resp["meta_info"]
                assert m["completion_tokens"] == 1 and not m["num_retractions"]
                vals = {x[1]: x[0] for x in m["output_token_ids_logprobs"][0]}
                lp = [vals[k] for k in label_ids]
                assert all(math.isfinite(x) for x in lp)
                best = lp.index(max(lp))
                correct += int(best == g)
                print(
                    json.dumps(
                        dict(
                            sha=hashlib.sha256(p.encode()).hexdigest(),
                            pred=best,
                            correct=best == g,
                            logprobs=lp,
                            n=m["prompt_tokens"],
                            cached=m["cached_tokens"],
                            dp=m["dp_rank"],
                        )
                    ),
                    file=dst,
                )
            dst.flush()
    print("MCQ", correct, len(rows))
