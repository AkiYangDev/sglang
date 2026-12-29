"""SGLang offset and rolling-buffer tests. No server or model weights."""

import asyncio
import hashlib
from typing import Optional
from urllib.request import urlopen

import torch

from adapter import extract, processor, root
from spans import examples

source = root / "slice_9adc.py"
if not source.exists():
    url = "https://raw.githubusercontent.com/sgl-project/sglang/9adc3120b8801bd0ccaa83c3aafc86777abe1df6/python/sglang/srt/managers/mm_schedule.py"
    with urlopen(url, timeout=45) as r:
        source.write_bytes(r.read())
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "ef4f4bef801bb746ba9985518d47e0dde4c1710ccdc167702bd55318aa6eb71e"
)

ops = extract(
    source.name,
    {"_item_overlap", "_slice_item_chunk"},
    MultimodalDataItem=object,
    Optional=Optional,
    Tuple=tuple,
    torch=torch,
)
prompt, orders = examples()
for batch in orders:
    out = asyncio.run(processor.process_mm_data_async(batch, prompt, None))
    before = out.input_ids.index(42)
    print("middle", before, "total", len(out.input_ids))

    def rows(start, stop, items=out.mm_items):
        result = [None] * (stop - start)
        for item in items:
            length = ops["_item_overlap"](item, start, stop)
            if length is None:
                continue
            a, b = item.offsets[0]
            assert length == b - a + 1
            # Encode the request position as an embedding with one column.
            emb = torch.arange(a, b + 1)[:, None]
            chunk, last = ops["_slice_item_chunk"](emb, item, start, stop - start)
            first = last - len(chunk)
            clipped, _ = ops["_slice_item_chunk"](
                emb[first:], item, start, stop - start, first
            )
            torch.testing.assert_close(chunk, clipped)
            offset = a + first - start
            result[offset : offset + len(chunk)] = chunk.flatten().tolist()
        return result

    full = rows(0, len(out.input_ids))
    assert [i for i, v in enumerate(full) if v is None] == [0, before, 378]
    # Independent oracle: placeholders in the expanded request, not the slice helper.
    expected = [
        i if token == processor.image_token_id else None
        for i, token in enumerate(out.input_ids)
    ]
    assert full == expected
    for item in out.mm_items:
        n = ops["_item_overlap"](item, 182, 190)
        if n is None:
            continue
        a, b = item.offsets[0]
        piece, stop = ops["_slice_item_chunk"](torch.arange(n)[:, None], item, 182, 8)
        start = stop - len(piece)
        dest = a + start - 182
        print(
            "span",
            a,
            b,
            "whole",
            n,
            "read",
            start,
            stop,
            "write",
            dest,
            dest + len(piece),
        )
        assert piece.flatten().tolist() == list(range(start, stop))
    for width in [1, 7, 64, 184, 185, 186, 192, 193, 379]:
        combined = []
        for start in range(0, len(full), width):
            combined += rows(start, min(start + width, len(full)))
        assert combined == full
    print("positions 182 through 189", rows(182, 190))
    print("9 chunk widths and cropped buffers OK")
