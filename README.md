# AscendOps MegaGate API regression

[PR #61681 at 1d8961e4](https://github.com/sgl-project/sglang/commit/1d8961e4335ae35f58358a1179a465b90fe9a2d6) with [sgl-kernel-npu #1403 at 54aea9a5](https://github.com/sgl-project/sgl-kernel-npu/commit/54aea9a53b9a2166fea3aaa731b3d57b285b46be). The tests overlaid the kernel package’s Python source on the installed native libraries. One 28-core 950DT, BF16, 384 experts, H = 5120, K = 6. The experiments used synthetic inputs and one device at a time.

| Checkout | Git tree | CPU | NPU |
| --- | --- | ---: | ---: |
| This PR alone | `8d5876be175cc9f8c48cba80489cbff4c9356377` | 258 passed | 195 passed |
| Four PRs | `c8d2d10c2ce608f70bd589da0646fb48fba4c442` | 263 passed | 200 passed |

The combined checkout starts at main `205a2b87` with #63114 `84d96591`. Apply [the resolved patch](after-63114.patch) instead of applying #61681 again, then merge #63242 `6208306c` and #63366 `bf025ef4`. The resolution retains both the gate attempt and the guard against running the shared FFN twice. The direct-slot probe uses controlled buffers, a test dispatcher and a simulated runtime context. It exercises the actual NPU gate, including graph capture and replay. It does not launch the distributed experts.

## Results

[Suite log](check.log) and [terminal replay](terminal.png). The operator probe compares the SGLang call to the previous gate entry and CANN using the same activations. A separate control makes the previous entry raise if the NPU router calls it. All 15 tested sizes matched exactly. The gate fell back at 8,193 rows with the default limit. The test used a 28-core 950DT and the [extended compatibility build](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/48ad4df5f054ba77e49abcdb6da3c7bf25090ec6), wheel SHA256 `8101e308f3c502c0775217cd2adcfba34ba98a3e87bee2ea3f06d49c1c7a0de7`. The reported missing cannbot-dsl dependency affects attention DSL operators. The graph checks here cover MegaGate only. The missing-backend and missing-symbol warnings come from explicit fallback tests.

The following checks ran separately with host-side test doubles.

- [Model call order](order.log) covers empty batches, fallback, fused routing, shared FFN and Hash inputs. It compares against `f04dcff4` in both checkouts.
- [Staged routes](staged.log) compares the IDs, recorder output and number of `torch.where` calls in 180 cases.
- [Shared admission](shared.log) checks GPU and SAIL routing predicates against main `205a2b87`. No GPU or SAIL execution was measured.

## Reproduce

Use the corresponding source checkout under `/tmp/alone` or `/tmp/stack` and the #1403 Python package under `/tmp/kernel`. Provide matching native libraries and install the selected provider build in the test environment. The [probe](probe.py) checks the source directories to prevent imports from a stale installation. Run from the checkout root.

```bash
export PYTHONPATH="$PWD/python:/tmp/kernel/python/sgl_kernel_npu:$PYTHONPATH"
export DG_MEGA_GATE_CANN_COMPAT=1
python3 /path/to/probe.py alone  # use stack for the combined checkout
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk,npu_routing}.py \
  test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
```

Run the CPU checks separately without NPU packages.

```bash
export PYTHONPATH="$PWD/python"
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py \
  test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py \
  test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py \
  test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```

[Terminal replay of selected log lines](terminal.png). No full-model evaluation or performance measurement was run for this revision.
