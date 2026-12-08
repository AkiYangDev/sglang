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


def test_c2_mqa_topk_respects_causal_bounds_at_score_ties():
    if not is_npu_arch35() or c2_mqa_ops() is None:
        pytest.skip("requires Ascend 950 with DeepGEMM and DeepSelect")

    # Every Q component is 1.0. Its score is therefore proportional to the
    # mean dequantized K component. Two packed FP4 components share each byte.
    q = torch.full((4, 32, 64), 0x22, dtype=torch.uint8, device="npu")
    q_scales = torch.full((4, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
    weights = torch.ones((4, 32), dtype=torch.bfloat16, device="npu")
    keys = torch.full((2, 64, 64), 0x22, dtype=torch.uint8)
    keys[1, [2, 5, 42]] = 0x44  # 2.0
    keys[0, 0] = 0x44
    keys[0, 1] = 0x66  # 4.0
    keys[0, 2] = 0x77  # 6.0, outside every query's causal bound
    key_scales = torch.full((2, 64, 4), 127, dtype=torch.uint8)
    key_scales[0, :, 0] = 128  # Double the first of four 32-component groups.
    packed = torch.cat((keys.flatten(1), key_scales.flatten(1)), dim=1).to("npu")
    metadata = SimpleNamespace(
        actual_seq_lengths_q_pa=torch.tensor([0, 4], dtype=torch.int32, device="npu"),
        c2_index_page_table=torch.tensor([[1, 0]], dtype=torch.int32, device="npu"),
    )
    final_lengths = torch.tensor([132], dtype=torch.int32, device="npu")
    with forward_context(ForwardContext(attn_backend=None)):
        selected = c2_decode_topk(
            SimpleNamespace(), metadata, q, q_scales, weights, packed, 64, final_lengths, 4
        ).cpu().long()

    score_bands = torch.ones(128)
    score_bands[[2, 5, 42]] = 2
    score_bands[64:67] = torch.tensor([2.5, 5.0, 7.5])
    for ids, visible in zip(selected, (64, 65, 65, 66)):
        assert ((0 <= ids) & (ids < visible)).all()
        assert (ids[1:] > ids[:-1]).all()
        # The tied IDs may differ from native QLI, but the chosen score
        # multiset, the causal range and the logical page order must agree.
        expected = score_bands[:visible].topk(4).values
        torch.testing.assert_close(score_bands[ids].sort(descending=True).values, expected)
