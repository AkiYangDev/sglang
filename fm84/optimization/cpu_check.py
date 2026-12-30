"""Compare the torch fallback in isolation on CPU, including input aliasing."""

from pathlib import Path
from typing import Optional

import torch

torch.set_num_threads(1)
torch.manual_seed(41)


def load_gate(file):
    source = Path(file).read_text()
    env = {
        "torch": torch,
        "Optional": Optional,
        "_cuda_kernels": lambda x: False,
        "_get_model_ops": lambda: None,
    }
    # replay.sh verifies both files by SHA-256 before the test.
    exec(source[source.index("def engram_gate(") : source.index("class Engram(")], env)  # noqa: S102
    return env["engram_gate"]


def compare(fn, inputs, ids, basis):
    out = fn(*inputs, 1e-6, 1e-6, ids, 0, basis)
    return (out, *torch.autograd.grad(out.sum(), inputs))


original = load_gate("orig.py")
candidate = load_gate("engram.py")
count = 0
for dtype in [torch.float32, torch.bfloat16]:
    for rotated in [False, True]:
        for masked in [False, True]:
            for n in [0, 1, 65, 513]:
                width, copies = 32, 4
                x = torch.randn(n, copies, width, dtype=dtype, requires_grad=True)
                kv = torch.randn(
                    n, (copies + 1) * width, dtype=dtype, requires_grad=True
                )
                q, k = [
                    torch.randn(copies, width, requires_grad=True) for _ in range(2)
                ]
                basis = torch.randn(width, width) if rotated else None
                ids = torch.arange(n) % 3 if masked else None
                inputs = (x, kv, q, k)
                saved = [t.detach().clone() for t in inputs]

                expected = compare(original, inputs, ids, basis)
                actual = compare(candidate, inputs, ids, basis)
                for a, b in zip(expected, actual):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for t, s in zip(inputs, saved):
                    torch.testing.assert_close(t, s, rtol=0, atol=0)
                count += 1
print("CPU cases passed:", count)
