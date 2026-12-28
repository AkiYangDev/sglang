"""CPU check of selected SGLang EPD helpers, with synthetic features and token IDs.

In-process ZMQ only. No model execution, accelerator, router or live KV transfer.
The accompanying archive is git archive of the named upstream files and LICENSE.
"""
import ctypes
import hashlib
import itertools
import logging
import textwrap
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Optional
from zipfile import ZipFile

import msgspec
import numpy as np
import torch
import zmq

SOURCE = Path(__file__).with_name("sglang-source.zip")
REV = "f85f18620aab35c025dd3e30c3b9e7d1cbef50c6"
SHA256 = "3192101d451a3ba4681d86461837988c947d1db44e3d99baf00c473aa86b1636"
logger = logging.getLogger(__name__)


def load_helpers():
    # Execute only the pinned definitions. Skip top-level server initialization.
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Use the matching source archive")
    with ZipFile(SOURCE) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.endswith(".py")}

        def include(name, start=1, end=None):
            lines = z.read(names[name]).decode().splitlines()[start - 1:end]
            body = "from __future__ import annotations\n" + textwrap.dedent("\n".join(lines))
            exec(compile(body, names[name], "exec"), globals())

        include("modality")
        include("media_wire")
        include("wire", 14, 77)
        include("receiver", 77, 82)
        include("server", 391, 411)
        include("receiver", 460, 799)
        include("receiver", 819, 854)
        include("base_processor", 638, 703)
        include("base_processor", 761, 806)
        include("qwen3_vl", 1646, 1654)
        include("utils", 1079, 1202)


def expect_error(kind, action):
    try:
        action()
    except kind as error:
        print("rejected:", error)
    else:
        raise AssertionError("Invalid input was accepted")


def round_trip(index, grid, sender, receiver):
    # Distinct values make image swaps visible even when both shapes match.
    tensor = torch.full((256, 16384), index + 1, dtype=torch.bfloat16)
    part = EmbeddingData(create_part_req_id("r7", index), 2, index,
                         torch.tensor([grid]), Modality.IMAGE, tensor)
    metadata = part.encode_metadata()
    frame = TensorWrapper(tensor).__buffer__()
    sender.send_multipart([metadata, frame], copy=False)
    parts = receiver.recv_multipart(copy=False)
    received = EmbeddingData.decode_metadata(parts[0])
    if index == 1:
        expect_error(ValueError, lambda: received.load_zmq_embedding(
            [parts[0], memoryview(parts[1])[:-2]]))
    received.load_zmq_embedding(parts)
    assert torch.equal(received.embedding, tensor)
    assert _resolve_embedding_part_request_id(received, "r7") == "r7"
    return received


def check_images(sender, receiver):
    grids = [[1, 32, 32], [1, 16, 64]]
    whole = None
    for i in (1, 0):
        part = round_trip(i, grids[i], sender, receiver)
        whole = _aggregate_embedding_part(whole, part, "qwen3_vl")
        print("part", i, "ready", whole.ready, "slots", whole.ready_list)
        assert whole.ready == (i == 0)
    expect_error(ValueError, lambda: whole.add(part))
    packed = whole.get_embedding(is_concat=True)
    rows = packed[Modality.IMAGE]
    grid = whole.get_mm_extra_meta()["img_grid_thw"]
    assert grid.tolist() == grids
    assert (rows[:256] == 1).all() and (rows[256:] == 2).all()
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4096),
                            num_deepstack_embeddings=3)
    main, extra = separate_deepstack_embeds(model, rows)
    print("features", list(rows.shape), "widths", main.size(1), extra.size(1))
    print("grids", grid.tolist(), "first values", rows[[0, 256], 0].tolist())

    placeholder = [151652, 151655, 151653]
    prompt = [10] * 4 + placeholder + [20] * 3 + placeholder + [30] * 21
    processor = SimpleNamespace(IM_TOKEN_ID=151655, spatial_merge_size=2)
    ids, spans, _ = build_input_ids(processor, prompt, img_grid_thw=grid)
    assert spans == [(5, 260), (266, 521)] and len(ids) == 544
    print("prompt", len(ids), "image spans (inclusive)", spans)
    items = [SimpleNamespace(modality=Modality.IMAGE, offsets=[span],
                             precomputed_embeddings=chunk)
             for span, chunk in zip(spans, rows.chunk(2))]
    result = SimpleNamespace(mm_items=items)
    _validate_precomputed_embedding_layout(result, packed)
    items[0].precomputed_embeddings = rows[:255]
    expect_error(RuntimeError, lambda: _validate_precomputed_embedding_layout(result, packed))
    # Swap equal-sized tensors. The row check alone cannot identify their content.
    items[0].precomputed_embeddings, items[1].precomputed_embeddings = rows.chunk(2)[::-1]
    _validate_precomputed_embedding_layout(result, packed)
    assert items[0].precomputed_embeddings[0, 0] == 2
    print("swapped images: row check passed, marker check failed as expected")
    print("BF16 MiB: features", rows.nbytes / 2**20,
          "dense KV estimate", len(ids) * 36 * 2 * 8 * 128 * 2 / 2**20)


def check_prefill():
    class Buffers:
        output_customized_info = None
        output_ids = torch.zeros((1, 1), dtype=torch.int64)
        cached_tokens = torch.zeros((1, 16), dtype=torch.int64)
        bootstrap_room = torch.zeros((1, 1), dtype=torch.int64)

    Buffers._set_customized_info = _set_customized_info
    buf = Buffers()
    req = SimpleNamespace(
        metadata_buffer_index=0, customized_info=None, output_ids=[42],
        cached_tokens=0, cached_tokens_device=0, cached_tokens_host=0,
        cached_tokens_storage=0, get_mm_token_counts=lambda: (512, 0, 0),
        return_logprob=False, return_sampling_mask=False, hidden_states_tensor=None,
        bootstrap_room=731,
    )
    set_buf(buf, req)
    print("metadata: room", buf.bootstrap_room.item(), "token", buf.output_ids.item(),
          "image positions", buf.cached_tokens[0, 4].item())
    assert (buf.output_ids.item(), buf.bootstrap_room.item()) == (42, 731)
    req.output_ids.clear()
    set_buf(buf, req, first_output_id=43)
    assert buf.output_ids.item() == 43
    print("early metadata: token", buf.output_ids.item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    load_helpers()
    with zmq.Context() as ctx, ctx.socket(zmq.PULL) as rx, ctx.socket(zmq.PUSH) as tx:
        tx.sndtimeo = rx.rcvtimeo = 5000
        rx.bind("inproc://image-parts")
        tx.connect("inproc://image-parts")
        check_images(tx, rx)
    check_prefill()
