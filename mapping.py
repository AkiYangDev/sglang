"""Read the original safetensors header; check names, axes, TP and bias."""

import hashlib
import json
import runpy
from urllib.request import urlopen

import torch
import torch.nn.functional as F

from first_block import inputs, pattern
from ranges import cache, part
from reference import root

file = root / "names_9adc.py"
if not file.exists():
    with urlopen(
        "https://raw.githubusercontent.com/sgl-project/sglang/9adc3120b8801bd0ccaa83c3aafc86777abe1df6/python/sglang/srt/model_loader/deepseek_v4_names.py",
        timeout=45,
    ) as r:
        file.write_bytes(r.read())
assert (
    hashlib.sha256(file.read_bytes()).hexdigest()
    == "fe40e72bf10b23d80aefc4e873d400c5414b775b81ff0cccdb813c62b6aa7322"
)
rename = runpy.run_path(str(file))["remap_weight_name_to_dpsk_hf_format"]
p = cache / "header3.cache"
if not p.exists():
    raw = part(3, 0, 65536)
    total = 8 + int.from_bytes(raw[:8], "little")
    if total > len(raw):
        raw += part(3, len(raw), total)
    p.write_bytes(raw[:total])
raw = p.read_bytes()
base = 8 + int.from_bytes(raw[:8], "little")
assert len(raw) == base
header = json.loads(raw[8:])
key = "vision.blocks.0.attn.wqkv.weight"
spec = header[key]
a, b = spec["data_offsets"]
assert (
    spec["shape"] == [3072, 1024]
    and spec["dtype"] == "BF16"
    and b - a == 3072 * 1024 * 2
)
print(
    "header bytes", base - 8, "base", base, "offsets", a, b, "file", base + a, base + b
)
with torch.inference_mode():
    x, block, _, _ = inputs()
    meta = json.loads((cache / "3.json").read_text())
    names = [rename(k) for k in meta]
    assert len(set(names)) == len(meta)
    for k in meta:
        if k != rename(k):
            print(k, "->", rename(k))
    w = block.attn.wqkv.weight
    bias = block.attn.wqkv.bias
    start, end = meta[key]["data_offsets"]
    first = min(header[k]["data_offsets"][0] for k in meta)
    assert (start + first, end + first) == (a, b)
    assert (cache / "3.bf16").read_bytes()[start:end] == bytes(
        w.bfloat16().view(torch.uint8).numpy()
    )
    red = block.norm1(x[:16]).double()
    color, _, _, _ = inputs(pattern())
    patterned = block.norm1(color[:16]).double()
    print(
        "distinct input rows red/pattern",
        len(torch.unique(red, dim=0)),
        len(torch.unique(patterned, dim=0)),
    )
    x = patterned
    w, bias = w.double(), bias.double()
    reference = F.linear(x, w, bias)
    for label, rows in [("red", red), ("pattern", patterned)]:
        a = F.linear(rows, w[:1536], bias[:1536])
        b = F.linear(
            rows,
            torch.cat([v[:512] for v in w.chunk(3)]),
            torch.cat([v[:512] for v in bias.chunk(3)]),
        )
        print(
            label,
            "wrong half max per Q K V",
            [round(float(t.abs().max()), 6) for t in (a - b).chunk(3, -1)],
        )
    for tp in [1, 2, 4, 8]:

        def shard(t, rank, tp=tp):
            return torch.cat([v.chunk(tp, 0)[rank] for v in t.chunk(3, 0)], 0)

        pieces = []
        for rank in range(tp):
            z = F.linear(x, shard(w, rank), shard(bias, rank))
            # Independent oracle: index the original projection by head, not by weight rows.
            heads = reference.view(len(x), 3, 16, 64)
            target = heads.narrow(2, rank * (16 // tp), 16 // tp).reshape(len(x), -1)
            torch.testing.assert_close(z, target, atol=1e-10, rtol=1e-10)
            pieces.append(z.chunk(3, -1))
        if tp == 2:
            naive = torch.cat([torch.cat(piece, -1) for piece in pieces], -1)
            assert not torch.allclose(naive, reference)
            print(
                "naive rank concatenation max abs",
                round(float((naive - reference).abs().max()), 6),
            )
        merged = torch.cat(
            [torch.cat(group, -1) for group in zip(*pieces, strict=True)], -1
        )
        torch.testing.assert_close(merged, reference, atol=1e-10, rtol=1e-10)
        print(
            "TP", tp, "one rank", tuple(shard(w, 0).shape), "local and reconstructed OK"
        )
    wrong = F.linear(x, w[:1536], bias[:1536])
    correct = F.linear(x, shard(w, 0, 2), shard(bias, 0, 2))
    assert wrong.shape == correct.shape and not torch.allclose(wrong, correct)
    print(
        "wrong contiguous half",
        tuple(wrong.shape),
        "max abs",
        round(float((wrong - correct).abs().max()), 6),
    )
