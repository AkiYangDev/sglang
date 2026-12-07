from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv41_c2_mqa import (
    c2_decode_topk,
    c2_mqa_ops,
    prepare_c2_rows,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_npu_ci


register_npu_ci(est_time=10, suite="extra-a-test-npu")


def test_c2_mqa_bounds_update_per_verify_row_on_graph_replay():
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")

    # Four queries for request zero, an empty request, and two queries for
    # request two. Two additional rows belong only to the graph bucket.
    lengths = torch.tensor([131, 0, 129], dtype=torch.int32, device="npu")
    cu_query_lens = torch.tensor([0, 4, 4, 6], dtype=torch.int32, device="npu")
    pages = torch.tensor([[2, 1], [7, 5], [4, 0]], dtype=torch.int32, device="npu")

    def build():
        return prepare_c2_rows(lengths, cu_query_lens, pages, 8)

    build()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        bounds, requests, page_table = build()

    graph.replay()
    assert bounds.cpu().flatten().tolist() == [64, 64, 65, 65, 64, 64, 0, 0]
    assert requests.cpu().tolist() == [0, 0, 0, 0, 2, 2, 3, 3]
    assert page_table.cpu().tolist() == [[2, 1]] * 4 + [[4, 0]] * 2 + [[0, 0]] * 2

    lengths.copy_(torch.tensor([128, 0, 132], dtype=torch.int32, device="npu"))
    graph.replay()
    assert bounds.cpu().flatten().tolist() == [62, 63, 63, 64, 65, 66, 0, 0]


def test_c2_mqa_rebuilds_plan_after_warmup():
    if not is_npu_arch35() or c2_mqa_ops() is None:
        pytest.skip("requires Ascend 950 with DeepGEMM and DeepSelect")

    # Capture reuses the same ForwardBatch and metadata from warmup.
    batch = SimpleNamespace()
    metadata = SimpleNamespace(
        actual_seq_lengths_q_pa=torch.tensor([0, 2], dtype=torch.int32, device="npu"),
        c2_index_page_table=torch.tensor([[0, 1]], dtype=torch.int32, device="npu"),
    )
    lengths = torch.ones(1, dtype=torch.int32, device="npu")
    q = torch.zeros((4, 32, 64), dtype=torch.uint8, device="npu")
    scales = torch.full((4, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
    weights = torch.ones((4, 32), dtype=torch.bfloat16, device="npu")
    packed = torch.zeros((2, 64 * 68), dtype=torch.uint8, device="npu")
    packed[:, 64 * 64 :] = 127

    def run():
        with forward_context(ForwardContext(attn_backend=None)):
            return c2_decode_topk(
                batch, metadata, q, scales, weights, packed, 64, lengths, 16
            )

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = run()

    lengths.fill_(131)
    graph.replay()
    observed = result.cpu()
    assert ((observed[:2] >= 0) & (observed[:2] < 65)).all()
    assert (observed[2:] == -1).all()
