import pytest
import torch

from sglang.kernels.ops.speculative.dspark.static_accept_tail import (
    static_accept_tail,
    static_accept_tail_torch,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=12, suite="extra-a-test-npu")


@pytest.mark.parametrize("mode", ["greedy", "simulated", "simulated_bonus_parts"])
def test_static_accept_tail_aclgraph(mode):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")

    bs, stride = 8, 4
    cpu = {
        "candidates": torch.arange(bs * stride).view(bs, stride),
        "target_predict": torch.zeros(bs * stride, dtype=torch.int64),
        "seq_lens": torch.arange(bs, dtype=torch.int64) + 131072,
        "verify_lens": torch.tensor([4, 3, 2, 1, 0, 4, 2, 0], dtype=torch.int32),
        "gate": torch.ones(1, dtype=torch.int32),
        "correct_len_out": torch.empty(bs, dtype=torch.int64),
        "bonus_out": torch.empty(bs, dtype=torch.int64),
        "cap_trim_lens_out": torch.empty(bs, dtype=torch.int32),
        "commit_lens_out": torch.empty(bs, dtype=torch.int32),
        "new_seq_lens_out": torch.empty(bs, dtype=torch.int64),
        "out_tokens_out": torch.empty((bs, stride), dtype=torch.int64),
        "gated_commit_lens_out": torch.empty(bs, dtype=torch.int32),
    }
    device = {name: tensor.npu() for name, tensor in cpu.items()}
    if mode != "greedy":
        cpu["simulated_correct_len"] = torch.zeros(1, dtype=torch.int64)
        device["simulated_correct_len"] = cpu["simulated_correct_len"].npu()
    if mode == "simulated_bonus_parts":
        cpu["target_predict"] = device["target_predict"] = None
        scores = torch.tensor([[1.0, 2.0, 2.0, 0.0]]).expand(bs, 4).contiguous()
        token_ids = torch.tensor([[7, 5, 3, 1]], dtype=torch.int32).repeat(bs, 1)
        cpu["bonus_parts"] = (scores, token_ids, 129280)
        device["bonus_parts"] = (scores.npu(), token_ids.npu(), 129280)

    static_accept_tail(**device)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        static_accept_tail(**device)

    for case in range(stride):
        cpu["candidates"].add_(1)
        cpu["gate"].fill_(case % 2)
        device["candidates"].copy_(cpu["candidates"])
        device["gate"].copy_(cpu["gate"])
        if cpu["target_predict"] is not None:
            target = cpu["target_predict"].view(bs, stride)
            target[:, :-1] = cpu["candidates"][:, 1:]
            target[:, -1] = 129279
            if case < stride - 1:
                target[0, case] = 129278
            device["target_predict"].copy_(cpu["target_predict"])
        if mode != "greedy":
            cpu["simulated_correct_len"].fill_(case)
            device["simulated_correct_len"].copy_(cpu["simulated_correct_len"])

        static_accept_tail_torch(**cpu)
        graph.replay()
        for name in cpu:
            if name.endswith("_out"):
                torch.testing.assert_close(device[name].cpu(), cpu[name], rtol=0, atol=0)
