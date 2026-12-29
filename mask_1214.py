"""Inspect local attention indices only. Uses the pinned sources in manifest.json."""

import ast
from functools import lru_cache

import torch
from PIL import Image

from reference import args, root, sg, t

tree = ast.parse((root / "hf_model.py").read_text("utf8"))
name = "get_window_topk_idxs"
fn = next(
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name == name
)
env = {"torch": torch, "lru_cache": lru_cache}
exec(compile(ast.Module([fn], []), "hf_model.py", "exec"), env)  # noqa: S102 - selected function from the hash-verified source
indices = env[name]
window = t["sliding_window"]
print("window", window, "first four compression ratios", t["compress_ratios"][:4])
end = 0
types = []
for color in ["red", "blue"]:
    with Image.open(color + ".png") as im:
        _, vh, vw, h, w = sg.patchify_image(im, args)
        types.append(sg.image_token_types(h, w))
        n = types[-1].numel()
        print(
            color,
            im.size,
            "patch grid",
            (vh, vw),
            "merged",
            (h, w),
            "span",
            end,
            end + n - 1,
        )
        end += n

# Minimal example: no chat template, two image spans and one text position.
prefill = indices(window, 1, end + 1, 0)[0]
for pos, row in enumerate(prefill):
    valid = row[row >= 0]
    torch.testing.assert_close(
        valid, torch.arange(max(0, pos + 1 - window), pos + 1, dtype=row.dtype)
    )
    assert (row[len(valid) :] == -1).all()
    if pos in (0, 1, window - 1, window, end):
        print(
            "query",
            pos,
            "valid",
            int(valid[0]),
            "..",
            int(valid[-1]),
            "unused",
            int((row == -1).sum()),
        )
# Check the two-layer path in this specific pair of images.
assert t["compress_ratios"][:2] == [0, 0]
assert types[0][169] == types[1][241 - len(types[0])] == sg.IMAGE
assert 169 in prefill[241] and 241 in prefill[end] and 169 not in prefill[end]
print("local path", 169, "->", 241, "->", end)
# Compare a single next step with recomputing the full extended prompt.
pos = end + 1
slots = indices(window, 1, 1, pos)[0, 0]
logical = indices(window, 1, pos + 1, 0)[0, -1]
torch.testing.assert_close(slots, logical % window)
print(
    "decode",
    pos,
    "logical",
    int(logical[0]),
    "..",
    int(logical[-1]),
    "ring",
    int(slots[0]),
    "..",
    window - 1,
    "then 0 ..",
    int(slots[-1]),
)
