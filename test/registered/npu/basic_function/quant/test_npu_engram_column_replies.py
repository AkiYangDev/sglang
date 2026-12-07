import pytest
import torch
from sglang.srt.hardware_backend.npu.modules.engram_column_exchange import (
    assemble_engram_replies,
    pack_fp8_engram_replies,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def test_packed_engram_replies_on_graph_replay():
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")

    dim, scale_group = 256, 32
    row_start, shard_rows = 16_000_001, 7
    codes = (torch.arange(shard_rows * dim).view(shard_rows, dim) % 255).byte()
    codes.masked_fill_(codes == 127, 128)
    exponents = torch.arange(shard_rows * (dim // scale_group))
    exponents = (exponents.view(shard_rows, -1) % 15 + 116).byte()
    exponents[0, 0] = 0
    weight = codes.to("npu").view(torch.float8_e4m3fn)
    scale = exponents.to("npu").view(torch.float8_e8m0fnu)
    ids = torch.empty((3, 3), dtype=torch.int64, device="npu")
    slots = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    slots_npu = slots.to("npu")

    def verify(local_ids, packed, output):
        owned = (local_ids >= 0) & (local_ids < shard_rows)
        safe_ids = torch.where(owned, local_ids, 0)
        payload = torch.cat((codes[safe_ids], exponents[safe_ids]), dim=-1)
        payload.masked_fill_(~owned.unsqueeze(-1), 0)
        torch.testing.assert_close(packed.cpu(), payload, rtol=0, atol=0)

        q = codes.view(torch.float8_e4m3fn).float()[safe_ids]
        s = torch.exp2(exponents[safe_ids].float() - 127)
        values = q.unflatten(-1, (-1, scale_group)) * s.unsqueeze(-1)
        values = values.flatten(-2).bfloat16().masked_fill(~owned.unsqueeze(-1), 0)
        padded = torch.cat((values, values.new_zeros((1, 3, dim))))
        expected = padded[slots.long()].sum(dim=1).add_(0.0).transpose(0, 1)
        assert torch.equal(
            output.cpu().view(torch.int16), expected.reshape(3, -1).view(torch.int16)
        )

    def run():
        packed = pack_fp8_engram_replies(ids, weight, scale, row_start)
        output = assemble_engram_replies(
            packed, slots_npu, dim, scale_group=scale_group
        )
        return packed, output

    first = torch.tensor([[0, -1, 6], [-1, 1, 7], [2, 3, -1]])
    ids.copy_(first + row_start)
    verify(first, *run())
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        packed, output = run()
    second = torch.tensor([[-1, 6, -1], [5, -1, 0], [7, 4, 1]])
    ids.copy_(second + row_start)
    graph.replay()
    verify(second, packed, output)
