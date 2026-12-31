# AscendOps provider checks at `b1ed2e07`

[Source](https://github.com/sgl-project/sglang/commit/b1ed2e075da95e96a53fce12a8f495da67c556d4) with SGLang main `6fa9e832`. The standalone runtime tree (`python/sglang`) was `708f0f37cc994a9c1f4aa0988164bb571bace5a8`. The stacked runtime tree on main `342e64dd` with #61681 `542ee852`, #63242 `0d88ae6d` and #63366 `df573ba5` was `6e0fa4424c34f10e9b1ee1c7a5a4dab9be2252c7`. Both test environments loaded the checkout via `PYTHONPATH`.

## Eight-device operator probe

Run from the SGLang checkout, with `PROBES` set to the directory containing these files. The run used 8 idle 950DT devices on one host, 28 AI cores per device, Linux aarch64, PyTorch 2.13.0 and the [DeepGEMM-Ascend wheel at ee7cdcca806a](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/751d5e07a99de3cc7e15dc1653dcfcf7072119bf/wheels). This topology uses HCCL layer 0 for UBMEM. Check the layer on other hosts.

```bash
export PYTHONPATH="$PWD/python:$PROBES:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1
DG_EP8_NETWORK_LAYER_INDEX=0 torchrun --standalone --nproc-per-node=8 "$PROBES/ep.py"
```

The probe injects runtime settings and per-rank row counts. It uses the actual SGLang weight packing, AscendOps dispatch, shared workspace, NPU quantization and DeepGEMM collective. For an active token, the shared expert contributes 0.75 in every column. Routed expert `i` contributes only in output column `i`. Each token selects six experts with distinct weights and every fifth input is zero. For the negative control, shifting all IDs by 48 must change exactly 12 columns per rank relative to the original single-token reference and still reproduce the shifted reference exactly. See [the source of projection()](https://github.com/AkiYangDev/sgl-kernel-npu/blob/5762dc343c75afcb40adbdc956ba364e99a1a8ef/tests/python/operators/moe/deepgemm_mega_moe_worker.py). The two paths either copy route tensors or write them into borrowed slots before dispatch. The expected BF16 value includes the unscaled shared contribution and a 1.5 multiplier on the routed sum. No model weights, scheduler, graph replay or serving throughput are involved. The dependency warning in `ep.log` concerns DSL attention operators outside this test.

## Host checks

Run `python3 "$PROBES/smoke.py"` in a CPU environment without DeepGEMM. This tests the CANN selection and dispatch/Combine contract with injected parallel settings. It also checks workspace sizes with a stub provider, local and peer bounds at 640 and 641 rows and the model's post-combine logic with stub experts. It does not launch CANN kernels or run a speculative model. The three MoE unit files are `test_ascend_ops.py`, `test_a5_megamoe_workspace.py` and `test_npu_topk.py`. The stacked suite adds `test_npu_dsv41_low_ratio_backend.py`. The final line of CPU test results covers three shared MoE files.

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
