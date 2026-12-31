# AscendOps DeepGEMM provider checks

SGLang #63114 at `c2211d31b4940fa0de27f39ed004a53754c0f26d`. The integration tree `2b7c961c88a7f709c45935754208e672a1454a45` includes this revision, #61681 `542ee852`, #63242 `0d88ae6d`, #63366 `df573ba5` and #63445 `fd354b26` on main `6c72b02e581f7a0fa975baadfb2323b413ec9b89`. All 120 simulated squash orders produced this tree.

On one host with eight idle 28-core 950DT devices per run, EP8, CANN 9.3.0.P250, Linux aarch64, torch 2.13.0, torch-npu 2.13.0.post1 and [DeepGEMM-Ascend ee7cdcca806a](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/751d5e07a99de3cc7e15dc1653dcfcf7072119bf/wheels). The Python dependency warning concerns unused DSL attention operators. The scripts inject scheduler metadata and parallel settings, use synthetic weights and run actual NPU kernels. No serving speed or GPQA measurement is inferred. Screenshots show Windows Terminal or console commands reading the stored logs.

Use a checkout of the indicated SGLang commit and set PROBES to this directory. The worker checks the import path used in the validation container. Set the checkout path to /tmp/suite, or update that assertion to match your local path. Network layer 0 is specific to the test hosts.

```bash
export PYTHONPATH="$PWD/python:$PROBES:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1 DG_EP8_NETWORK_LAYER_INDEX=0
torchrun --standalone --nproc-per-node=8 "$PROBES/ep.py"
```

Each routed expert writes a different output column. The gate and up weights select different K lanes and halves of E8M0 scale pairs. For active rows in the mixed batch the shared contribution is 0.75. The routed sum is multiplied by 1.5. The expert-ID shift is a negative control. Additional isolated and swapped inputs compute the shared contribution with the native MX quantization operator, including saturation of the shared activation for the swapped inputs.

Run `smoke.py` on CPU without DeepGEMM for fallback and capacity checks. The last part of `parent-integrated.log` compares the ungrouped softmax path with #63445 to the old implementation at Top-32. From the integrated checkout, use a writable copy of the probes.

```bash
git show c2211d31b4940fa0de27f39ed004a53754c0f26d:python/sglang/srt/hardware_backend/npu/moe/topk.py > "$PROBES/pre_topk.py"
python3 "$PROBES/scale32.py"
```

## Unit commands

```bash
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py

# Additional CPU suites on #63114
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py \
  test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```
