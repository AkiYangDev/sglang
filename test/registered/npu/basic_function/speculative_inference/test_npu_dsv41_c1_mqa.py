from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv41_c1_mqa import c1_decode_topk, c1_mqa_ops
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_npu_ci


register_npu_ci(est_time=10, suite="extra-a-test-npu")


def test_c1_mqa_reloads_shared_keys_on_each_graph_replay():
    if not is_npu_arch35() or c1_mqa_ops() is None:
        pytest.skip("requires Ascend 950 with DeepGEMM and DeepSelect")

    rows, heads, page_size, block_size = 4, 32, 128, 8
    q = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device="npu")
    scales = torch.full((rows, heads, 2, 2), 127, dtype=torch.uint8, device="npu")
    weights = torch.ones((rows, heads), dtype=torch.bfloat16, device="npu")
    packed = torch.full((1, page_size * 68), 127, dtype=torch.uint8, device="npu")
    keys = packed[:, :page_size * 64].view(page_size, 64)

    def set_peaks(first):
        # FP4 1.0 in every lane, or 6.0 for the four winning tokens.
        keys.fill_(0x22)
        keys[first:first + 4].fill_(0x77)

    metadata = SimpleNamespace(
        actual_seq_lengths_q_pa=torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        c1_index_page_table=torch.zeros((1, 1), dtype=torch.int32, device="npu"),
    )
    final = torch.tensor([page_size], dtype=torch.int32, device="npu")
    # QLI's candidate order can differ from logical order.
    blocks = torch.arange(15, -1, -1, dtype=torch.int32, device="npu").repeat(rows, 1, 1)
    counts = torch.full((rows, 1), 16, dtype=torch.int32, device="npu")

    def run():
        outputs = []
        with forward_context(ForwardContext(attn_backend=None)):
            for _ in range(2):
                outputs.append(c1_decode_topk(
                    metadata, q, scales, weights, packed, page_size, final,
                    blocks, counts, block_size, k=4,
                ))
        return outputs

    set_peaks(8)
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run()

    for first in (8, 40, 8):
        set_peaks(first)
        graph.replay()
        expected = torch.arange(first, first + 4, dtype=torch.int32).repeat(rows, 1)
        for output in outputs:
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
