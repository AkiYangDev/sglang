"""Two CPU ranks. Use the pinned partition and reassembly functions verbatim."""

import ast
import itertools
from types import SimpleNamespace as NS
from typing import Optional, Sequence

import torch
from reference import args, root, sg

num_image_tokens = sg.num_image_tokens


def function(file, name):
    module = ast.parse((root / file).read_text(encoding="utf8"))
    (fn,) = [
        f for f in ast.walk(module) if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    scope = dict(globals())
    exec(compile(ast.Module([fn], []), file, "exec"), scope)
    return scope[name]


get_dp_encoder_lb_assignment = function("mm_utils.py", "get_dp_encoder_lb_assignment")
items = [
    NS(n_vit_h=h, n_vit_w=w, index=i)
    for i, (h, w) in enumerate([(12, 12), (18, 24), (12, 24)])
]
sizes = [x.n_vit_h * x.n_vit_w for x in items]
print("order, counts, loads", get_dp_encoder_lb_assignment(sizes, 2))
lengths = [22, 56, 38]
buffers = []
expected = [torch.full((n, 1), i + 1) for i, n in enumerate(lengths)]


def gather(local, dim):
    # The last four rows of rank 0 are unspecified padding.
    buffers.append(local)
    return torch.cat(buffers, dim) if len(buffers) == 2 else torch.zeros(120, 1)


def get_parallel():
    return NS(
        attn_tp_size=2, attn_tp_rank=len(buffers), attn_tp_group=NS(all_gather=gather)
    )


model = NS(
    config=NS(vision_downsample_ratio=args.vision_downsample_ratio, hidden_size=1),
    image_start=torch.zeros(1, dtype=torch.long),
    _encode_spans=lambda batch: [expected[x.index] for x in batch],
)
dispatch = function("deepseek_v4.py", "_get_image_feature_dp")
dispatch(model, items)  # first pass only produces rank 0's buffer
spans = dispatch(model, items)
assert all(torch.equal(a, b) for a, b in zip(spans, expected, strict=True))
assert all(len(x) == 60 for x in buffers)
print(
    "A B C offsets",
    [x.storage_offset() for x in spans],
    "lengths",
    list(map(len, spans)),
)

x = torch.tensor([[2.0, 3.0]])
w = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 0.0, 1.0]])
parts = [x @ part for part in w.chunk(2, dim=1)]
y = torch.cat(parts, 1)
assert torch.equal(y, x @ w)
partial = [a @ b for a, b in zip(parts, w.T.chunk(2, dim=0))]
assert torch.equal(sum(partial), y @ w.T)
print("TP", y.tolist(), [v.tolist() for v in partial], sum(partial).tolist())
experts = [lambda v: 2 * v, lambda v: 3 * v]
tokens = torch.tensor([1.0, 5.0])
result = torch.zeros_like(tokens)
for owner, indices, weights in [(0, [0], [0.75]), (1, [1, 0], [1.0, 0.25])]:
    result.index_add_(
        0,
        torch.tensor(indices),
        experts[owner](tokens[indices]) * torch.tensor(weights),
    )
assert result.tolist() == [2.25, 15.0]
print("EP", result.tolist())
values = torch.tensor([2.0, 4.0, 10.0, 12.0])
print(
    "equal scores, global mean",
    values.mean().item(),
    "wrong local means",
    [v.mean().item() for v in values.chunk(2)],
)

# Independent images use separate all-to-all attention within each image.
order, counts, loads = get_dp_encoder_lb_assignment(sizes, 2)
pairs = [
    sum(sizes[i] ** 2 for i in shard)
    for shard in (order[: counts[0]], order[counts[0] :])
]
print("within-image pairs", pairs, "ratio", pairs[0] / pairs[1])
# Positive weights after exponentiation with one global shift.
mass = torch.tensor([1.0, 1.0, 3.0, 3.0])
numer = [(v * w).sum() for v, w in zip(values.chunk(2), mass.chunk(2), strict=True)]
denom = [w.sum() for w in mass.chunk(2)]
combined = sum(numer) / sum(denom)
assert combined == (values * mass).sum() / mass.sum() == 9
print("weighted attention", combined.item())
