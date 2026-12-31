# AscendOps provider checks at `320dc418`

[Source](https://github.com/sgl-project/sglang/commit/320dc41823c3a473f2df4854a771ce7d4ce7fa34) with SGLang main `6fa9e832`. The standalone runtime tree (`python/sglang`) was `b538fba9e91cefa12b421de8562b66b14809ab07`. The stacked tree with #61681 `542ee852`, #63242 `0d88ae6d` and #63366 `df573ba5` was `cbe4bfbf9b406d450467d1c5caf421ad772d6f73`. Both test environments loaded the checkout via `PYTHONPATH`.

## Eight-device operator probe

Run from the SGLang checkout, with `PROBES` set to the directory containing these files. The run used 8 idle 950DT devices on one host, 28 AI cores per device, Linux aarch64, PyTorch 2.13.0 and the [DeepGEMM-Ascend wheel at ee7cdcca806a](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/751d5e07a99de3cc7e15dc1653dcfcf7072119bf/wheels). This topology uses HCCL layer 0 for UBMEM. Check the layer on other hosts.

```bash
export PYTHONPATH="$PWD/python:$PROBES:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1
DG_EP8_NETWORK_LAYER_INDEX=0 torchrun --standalone --nproc-per-node=8 "$PROBES/ep.py"
```

The probe injects runtime settings and per-rank row counts. It uses the actual SGLang weight packing, AscendOps dispatch, shared workspace, NPU quantization and DeepGEMM collective. Synthetic projections select the first coordinate, with unit input and unit scales. See [the source of projection()](https://github.com/AkiYangDev/sgl-kernel-npu/blob/5762dc343c75afcb40adbdc956ba364e99a1a8ef/tests/python/operators/moe/deepgemm_mega_moe_worker.py). The two paths either copy route tensors or write them into borrowed slots before dispatch. The expected BF16 value includes the unscaled shared contribution and a 1.5 multiplier on the routed sum. No model weights, scheduler, graph replay or serving throughput are involved. The dependency warning in `ep.log` concerns DSL attention operators outside this test.

## Host checks

Run `python3 "$PROBES/smoke.py"` in a CPU environment without DeepGEMM. This tests the CANN selection and dispatch/Combine contract with injected parallel settings. It does not launch CANN kernels. The three MoE unit files are `test_ascend_ops.py`, `test_a5_megamoe_workspace.py` and `test_npu_topk.py`. The stacked suite adds `test_npu_dsv41_low_ratio_backend.py`. The final line of CPU test results covers three shared MoE files.

```bash
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py
# On the stacked checkout, repeat with the attention test added.
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py \
  test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```

The terminal screenshot shows excerpts of the saved logs after the runs.
