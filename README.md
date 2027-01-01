# AscendOps MegaGate API regression

[PR #61681 at f04dcff4](https://github.com/sgl-project/sglang/commit/f04dcff413b7cef81a168172febc132a2d72cd88) with [sgl-kernel-npu #1403 at 54aea9a5](https://github.com/sgl-project/sgl-kernel-npu/commit/54aea9a53b9a2166fea3aaa731b3d57b285b46be). The tests overlaid the kernel package’s Python source on the installed native libraries. One 28-core 950DT, BF16, 384 experts, H = 5120, K = 6. The experiments used synthetic inputs and one device at a time.

| Checkout | Git tree | CPU | NPU |
| --- | --- | ---: | ---: |
| This PR alone | `60cdb47188f9a6b3a06859b845d83be57864654c` | 258 passed | 195 passed |
| Four PRs | `5f75d07bc75875847d6a3531e3cd316cb6b283a5` | 263 passed | 200 passed |

The combined checkout starts at main `205a2b87` with #63114 `84d96591`. Apply [the resolved patch](after-63114.patch) instead of applying #61681 again, then merge #63242 `6208306c` and #63366 `bf025ef4`. The resolution retains both the gate attempt and the guard against running the shared FFN twice. The direct-slot probe uses controlled buffers, a test dispatcher and a simulated runtime context. It exercises the actual NPU gate, including graph capture and replay. It does not launch the distributed experts.

## Results

- [Unit suites and initial probe](unit.log) used `ee7cdcca806a`. [The probe](probe-unit.py) first checked exact agreement against the former call at 14 sizes. It also reported differences from CANN on this build, which does not expose the compatibility switch.
- [Original compatibility build](original.log) used `b37634a` (wheel `4c483443e7a2`). All 15 sizes agreed with the former call. The first 13 matched CANN. At 2,049 and 8,192 rows the build was outside its compatibility range. The two extra lines report mismatched elements, not token counts. The probe used the same inputs as the extended run and restricted its CANN assertions to the 13 in-range sizes.
- [Extended build](extended.log) used [48ad4df](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/48ad4df5f054ba77e49abcdb6da3c7bf25090ec6) built with `DG_BUILD_FULL=1`. The local wheel SHA256 was `8101e308f3c502c0775217cd2adcfba34ba98a3e87bee2ea3f06d49c1c7a0de7`. All 15 sizes matched both the former call and CANN exactly for IDs and weights. The probe sets the old shared gate entry to raise during SGLang routing. It keeps a separate reference to the original function for comparison.
- The last warnings in each operator check come from deliberately injecting a missing dependency and removing the public symbol. An invalid-input error must propagate. [Host admission checks](shared.log) compare GPU and SAIL predicates with main using simulated inputs.

## Reproduce

Use the corresponding source checkout under `/tmp/alone` or `/tmp/stack` and the #1403 Python package under `/tmp/kernel`. Provide matching native libraries and install the selected provider build in the test environment. The [probe](probe.py) checks the source directories to prevent imports from a stale installation. Run from the checkout root.

```bash
export PYTHONPATH="$PWD/python:/tmp/kernel/python/sgl_kernel_npu:$PYTHONPATH"
export DG_MEGA_GATE_CANN_COMPAT=1
python3 /path/to/probe.py alone  # use stack for the combined checkout
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit   test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk,npu_routing}.py   test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
```

Run the CPU checks separately without NPU packages.

```bash
export PYTHONPATH="$PWD/python"
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit   test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py   test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py   test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py   test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```

[Terminal replay of selected log lines](gate.png). No full-model evaluation or performance measurement was run for this revision.
