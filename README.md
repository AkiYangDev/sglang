# AscendOps activation staging and softmax Top-32

The #63114 checkout is `86eef81ba8eaae7bd9ec2f7a3e9b0d8e9d2684e3`. The combined tree `e3aa88ff613f59437340383efc22d2847e1bfac9` uses main `7befe72e`, #63114, #61681 `542ee852`, #63445 `fd354b26`, #63242 `0d88ae6d` and #63366 `df573ba5`. All 120 simulated squash orders produced this tree. #63445 also ran independently at `fd354b267d9ff1889e781f3091038552ce1aca66`.

## Eight-device operator probe

Run from the SGLang checkout, with `PROBES` set to the directory containing these files. The run used 8 idle 950DT devices on one host, 28 AI cores per device, Linux aarch64, PyTorch 2.13.0 and the [DeepGEMM-Ascend wheel at ee7cdcca806a](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/751d5e07a99de3cc7e15dc1653dcfcf7072119bf/wheels). This topology uses HCCL layer 0 for UBMEM. Check the layer on other hosts.

```bash
export PYTHONPATH="$PWD/python:$PROBES:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1
DG_EP8_NETWORK_LAYER_INDEX=0 torchrun --standalone --nproc-per-node=8 "$PROBES/ep.py"
```

The probe injects runtime settings and per-rank row counts. It uses the actual SGLang weight packing, AscendOps dispatch, shared workspace, NPU quantization and DeepGEMM collective. For an active token, the shared expert contributes 0.75 in every column. Routed expert `i` contributes only in output column `i`. Each token selects six experts with distinct weights and every fifth input is zero. For the negative control, shifting all IDs by 48 must change exactly 12 columns per rank relative to the original single-token reference and still reproduce the shifted reference exactly. See [the source of projection()](https://github.com/AkiYangDev/sgl-kernel-npu/blob/5762dc343c75afcb40adbdc956ba364e99a1a8ef/tests/python/operators/moe/deepgemm_mega_moe_worker.py). The two paths either copy route tensors or write them into borrowed slots before dispatch. The expected BF16 value includes the unscaled shared contribution and a 1.5 multiplier on the routed sum. No model weights, scheduler, graph replay or serving throughput are involved. The dependency warning in `ep.log` concerns DSL attention operators outside this test.

## Host checks

Run `python3 "$PROBES/smoke.py"` in a CPU environment without DeepGEMM. This tests the CANN selection and dispatch/Combine contract with injected parallel settings. It also checks workspace sizes with a stub provider, local and peer bounds at 640 and 641 rows and the model's post-combine logic with stub experts. It does not launch CANN kernels or run a speculative model.

## Top-32 on one 950DT

The last part of `npu.log` covers the combined tree. `softmax.log` covers #63445 alone. Both compare the ungrouped, unbiased softmax path against PyTorch for 1 and 128 rows with 64 experts. The baseline Top-K module matches #63445's parent and #63114 byte for byte. The probe intercepts finalization before expert remapping to read the actual gate outputs. To reproduce from either fixed checkout with the current PR commits available locally, use a writable copy of this directory.

```bash
export PYTHONPATH="$PWD/python:$PROBES:$PYTHONPATH"
git show fd354b267d9ff1889e781f3091038552ce1aca66^:python/sglang/srt/hardware_backend/npu/moe/topk.py > "$PROBES/pre_topk.py"
python3 "$PROBES/scale32.py"
```

## Unit checks

The CPU and Ascend environments ran these three files on #63114 and the combined checkout. The independent #63445 run used the same three files. On CPU, #63114 also ran the shared expert and MoE regression suites. The screenshots show commands reading raw logs after execution.

```bash
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py

# Additional CPU suites on #63114
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py \
  test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```
