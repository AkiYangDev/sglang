"""Byte parity with the native V4.1 FlashMLA writer across graph replays."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.dsv4.dsv41_decode_kv_store import (
    rotate_and_store_main_kv,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_flashmla_kv import store_flashmla_kv
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35


@pytest.mark.skipif(not is_npu_arch35(), reason="requires Ascend 950")
@pytest.mark.parametrize("rotary_dim", [64, 128])
def test_decode_write_replay(rotary_dim):
    torch.manual_seed(47)
    rows, page = 7, 128
    angle = torch.randn(257, rotary_dim // 2)
    freqs = torch.polar(torch.ones_like(angle), angle).to("npu")
    table = Dsv4NpuRoPE.for_freqs(freqs)
    cos, sin = table.ensure_tables(torch.bfloat16)
    table.ensure_tables(torch.float32)
    x = torch.randn(rows, 512, device="npu", dtype=torch.bfloat16)
    pos = torch.arange(rows, device="npu")
    slots = torch.arange(rows, device="npu", dtype=torch.int32)
    # The gap at the end of each physical page must remain untouched too.
    storage = torch.full((3, page + 1, 1, 288), 165, dtype=torch.uint8, device="npu")
    expected = torch.empty_like(storage)
    cache = storage[:, :page]

    def write():
        rotate_and_store_main_kv(x, cos, sin, pos, slots, cache)

    write()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write()

    for mapping in ([0, -1, 127, 128, 254, 255, 383], [-1] * rows, [383, 254, -1, 0, 128, 256, 1]):
        storage.fill_(165)
        expected.fill_(165)
        x.copy_(torch.randn_like(x))
        before = x.clone()
        pos.copy_(torch.randint(257, (rows,), device="npu"))
        slots.copy_(torch.tensor(mapping, device="npu", dtype=slots.dtype))
        rotated = x.clone()
        c, s = table.get_cos_sin(pos, x.dtype, view_4d=True, allow_build=False, cache_dtype=torch.float32)
        Dsv4NpuRoPE.apply_rotary_mul_inplace(rotated.view(rows, 1, 512), None, c, s, 512 - rotary_dim)
        store_flashmla_kv(rotated, expected[:, :page], slots)
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(x, before)
        assert torch.equal(storage, expected)
