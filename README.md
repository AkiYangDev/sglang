# Shared FFN dispatch in DeepseekV2MoE

The only change between `17437524` and `b4039dd3c9ba6da9a38e082822a88c521732bdb5` is in `python/sglang/srt/models/deepseek_v2.py`. The standalone CPU probe runs `forward_deepep` on real CPU tensors with simulated experts, streams and events. Its 36 cases cover separate, Combine and shared-slot execution, zero or three rows, default or alternate streams (including breakable capture), and both scale policies. It checks the expected call order and output values. The digest covers the call sequences and outputs. Both revisions produced the same digest.

The stacked CPU probe uses the same cases with simulated MegaGate hits and misses. The tree `566e11d9fe9996505e28439e435445c0da48d120` combines main `b57aaa8a`, this change, #61681 `542ee852`, #63445 `fd354b26`, #63242 `0d88ae6d` and #63366 `df573ba5`. All 120 simulated squash orders produced that tree.

## Reproduction

From the SGLang source root, set `E` to the directory containing these probes. The CPU environment omits torch-npu, sgl-kernel-npu and DeepGEMM. The standalone probe and model tests use the PR by itself.

```bash
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python3 "$E/guard-smoke.py"
python3 "$E/guard_check.py"
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py \
  test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```

Run `guard_stack_check.py` instead of `guard_check.py` on the combined tree. Run the following suite on the combined tree in the CPU environment and on the standalone PR in the Ascend environment (950DT, CANN 9.3.0.P250).

```bash
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py
```

These unit checks do not establish GPU stream timing or model accuracy. The screenshot is a terminal replay of the saved logs.
