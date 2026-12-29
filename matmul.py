"""Check the matrix ledger against an actual 1214 vision forward trace."""

import json
from pathlib import Path

record = json.loads(Path("shapes.json").read_text())
steps = record["operations"][0]
assert len(steps) == 163
n, d, f = 1620, 1024, 2816
assert steps[0] == ["patch", n, 588, d]
block = [
    ["qkvo", n, d, 3 * d],
    ["attention", 16, n, 64],
    ["qkvo", n, d, d],
    ["mlp", n, d, 2 * f],
    ["mlp", n, f, d],
]
assert steps[1:-2] == block * 32
assert steps[-2:] == [["aligner", 180, 9216, 5120], ["aligner", 180, 5120, 5120]]


def linear(label, m, k, p):
    # Per-operator BF16 operand and result payload, no bias or intermediate workspace.
    size = 2 * (m * k + k * p + m * p)
    flops = 2 * m * k * p
    print(
        f"{label:9} {m:5} {k:5} {p:5} {flops:14} {size:11} {size / 2**20:9.3f} {flops / size:8.2f}"
    )
    return flops


print("operator      M     K     N          FLOPs       bytes       MiB  FLOPs/B")
patch = linear("patch", n, 588, d)
q = linear("qkv", n, d, 3 * d)
o = linear("out", n, d, d)
up = linear("gate+up", n, d, 2 * f)
down = linear("down", n, f, d)
a = linear("align1", 180, 9216, 5120)
b = linear("align2", 180, 5120, 5120)
pairs = 4 * n * n * d
one = q + o + up + down + pairs
assert patch + 32 * one + a + b == record["shapes"][0]["total"]
print(
    "attention",
    pairs,
    "block",
    one,
    "32 blocks",
    32 * one,
    "all",
    patch + 32 * one + a + b,
)
print("BF16 scores", 16 * n * n * 2, "BF16 Q,K,V,O", 4 * n * d * 2)
print("Same QKV projection, fewer rows for comparison")
for m in [1, 16, 128]:
    linear("example", m, d, 3 * d)
