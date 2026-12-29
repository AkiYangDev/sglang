"""CPU fake quantization of one vision projection. No packed weights."""

import torch
import torch.nn.functional as F

from first_block import inputs, pattern


def quant(x, kind, group=None):
    blocks = x.reshape(-1, group or x.shape[-1])
    limit = 448 if kind == "fp8" else 2 ** (kind - 1) - 1
    magnitude = blocks.abs().amax(-1, keepdim=True)
    scale = torch.where(magnitude == 0, 1.0, magnitude / limit)
    value = (blocks / scale).clamp(-limit, limit)
    if kind == "fp8":
        codes = value.to(torch.float8_e4m3fn).float()
    else:
        codes = value.round()
    return (codes * scale).view_as(x)


def relative(ref, x):
    return float(torch.linalg.vector_norm(x - ref) / torch.linalg.vector_norm(ref))


@torch.inference_mode()
def measure(name, image=None):
    x, block, _, _ = inputs(image)
    a = block.norm1(x)
    w = block.attn.wqkv.weight
    bias = block.attn.wqkv.bias
    y = F.linear(a, w, bias)
    print(name, "distinct rows", torch.unique(a, dim=0).shape[0])
    print("A W Y", tuple(a.shape), tuple(w.shape), tuple(y.shape))
    for label, wkind, akind, group in [
        ("W8 only", 8, None, None),
        ("A8 only", None, 8, None),
        ("W8A8", 8, 8, None),
        ("W4A8 row", 4, 8, None),
        ("W4A8 g128", 4, 8, 128),
        ("W4A8 g32", 4, 8, 32),
        ("FP8 E4M3FN", "fp8", "fp8", None),
    ]:
        qw = w if wkind is None else quant(w, wkind, group)
        qa = a if akind is None else quant(a, akind)
        pred = F.linear(qa, qw, bias)
        assert torch.isfinite(pred).all()
        if group:
            i, j = map(int, torch.unravel_index((y - pred).abs().argmax(), y.shape))
            print(
                "peak row col",
                i,
                j,
                "reference",
                round(float(y[i, j]), 6),
                "actual",
                round(float(pred[i, j]), 6),
            )
        print(
            label,
            "relative_pct",
            round(relative(y, pred) * 100, 4),
            "max_abs",
            round(float((y - pred).abs().max()), 6),
        )


measure("red")
measure("pattern", pattern())
