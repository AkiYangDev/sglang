# Earlier correctness results for [SGLang #63114](https://github.com/sgl-project/sglang/pull/63114)

These are archived observations at the revisions identified in each section. For the 84d96591 five-PR evaluation, see the [separate GPQA report](https://github.com/AkiYangDev/sglang/blob/43dd0db0a4a929ae948ce6378960f70c1e50fb83/README.md).

### Workspace checks at `87e602de`

With synthetic Flash weights on 8 × 28-core 950DT, injected decode settings, the #1404 Python overlay (`8d622a2a`) and DeepGEMM-Ascend `ee7cdcca806a`, the registered buffer measured **280 MiB per rank for 32 rows** and **380 MiB for 640 rows**. The MC2 environment setting was 8,192 and 0 respectively. Both cases matched the BF16 reference exactly for full and uneven EP8 batches including idle ranks. Replaying the MegaMoE graph with full inputs, three zeroed tail rows and full inputs again also matched.

CPU and Ascend each passed 54 MoE tests. CPU passed another 61 tests and 192 dispatcher boundary cases with injected settings. On `28659dbc` with #61681, #63242, #63366 and #63445, each passed 57 MoE tests after resolving #61681 locally in `mega_gate.py`, `deepseek_v2.py` and `ascend_ops.py`. No new end-to-end benchmark.

The previous `dc03d09b` passed ten synthetic EP8 comparisons including 4,097 rows and an idle rank, plus 24 CPU PD configuration cases.

### DSPARK allocation checks

With a 128-row capacity and Hash layers, registered workspace fell from **546 to 296 MiB per rank**. Unequal auto-mode layouts used 546 MiB in both runs. These measurements cover symmetric buffers only. The results below use `779d3a37` before the main-branch sync and the new capacity calculation.

Eight 28-core 950DT devices per run, CANN 9.3.0.P250, DeepGEMM-Ascend `ee7cdcca806a`. The [registration probe](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/workspace.py) used synthetic weights, injected runtime settings, 384 experts with Top-6 for the target and 128 with Top-3 for the draft. It checked allocation pointers and distinct views, then alternated 48 eager calls per case with copied and directly written routes. All four cases matched the BF16 reference exactly. The runs used separate hosts of the same type.

| Revision | Hash layers, general Combine | No Hash layers, auto Combine |
| --- | ---: | ---: |
| [Separate `c2211d31`](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/parent-workspace.log) | Separate | Separate |
| [Reuse `779d3a37`](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/child-workspace.log) | Shared | Separate |

[CPU](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/child-cpu.log) and [Ascend](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/child-npu.log) each passed 54 MoE tests and 8 subtests. The other 61 CPU tests and 37 subtests passed.

![Terminal reading the two registration logs and unit results](https://raw.githubusercontent.com/AkiYangDev/sglang/732ee710b22fc7c98fa35588e375868c5c54d023/workspace.png)

<details>
<summary>Negative control with forced sharing across Combine modes</summary>

The [kernel probe](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/fresh.py) bypassed the registration guard. Every policy received new allocations. In 48 alternating calls, forcing the target to general and draft to low latency produced **176 mismatched BF16 elements** when sharing and zero with independent allocations. The general/general and auto/auto controls were exact in both cases. Counts vary across runs. This demonstrates the hazard of switching modes on this build. Automatic selection did not produce the mixed pair here. The diagnostic checkout and the tested reuse revision have identical source trees.

[Raw log](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/fresh.log) · [Reproduction and run order](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/README.md) · [SHA-256](https://github.com/AkiYangDev/sglang/blob/732ee710b22fc7c98fa35588e375868c5c54d023/SHA256SUMS)

![Console reading the fresh-allocation comparison](https://raw.githubusercontent.com/AkiYangDev/sglang/732ee710b22fc7c98fa35588e375868c5c54d023/contrast.png)

</details>


### Provider checks at `c2211d31`

On eight 28-core 950DT devices with DeepGEMM-Ascend `ee7cdcca806a`, the [EP8 probe](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/ep.py) uses different gate and up coordinates, non-unit E8M0 scales in both halves of each pair and distinct output columns for routed experts. All ten checks matched the BF16 reference, including the 4,097-row batch with an empty peer, isolated shared and routed paths, exchanged gate and up inputs and zero inputs. Shifting the expert IDs by 48 changed exactly 12 columns per rank.

CPU and Ascend each passed 53 MoE tests and 8 subtests. A separate CPU run passed 61 shared MoE and model tests with 37 subtests. With #61681, #63242, #63366 and #63445 on main `6c72b02e`, all 120 simulated squash orders produced tree `2b7c961c`. CPU and Ascend each passed 56 MoE tests and 8 subtests on this tree. The Top-32 check includes #63445. Model scores and speed measurements below refer to earlier revisions.

[Reproduce](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/README.md) · [EP8 log](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/parent-full.log) · [CPU](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/parent-cpu.log) · [Ascend](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/parent-npu.log) · [Combined CPU](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/parent-stackcpu.log) · [Combined Ascend](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/parent-integrated.log) · [Checksums](https://github.com/AkiYangDev/sglang/blob/d823dd33d6cab706e877f34461a60b91b0d712ad/SHA256SUMS)

![Console reading the EP8 and regression logs](https://raw.githubusercontent.com/AkiYangDev/sglang/d823dd33d6cab706e877f34461a60b91b0d712ad/validation.png)


<details>
<summary>Earlier activation staging checks at `86eef81b`</summary>


AscendOps receives BF16 activations even when MegaGate writes routes directly. The [adapter change](https://github.com/sgl-project/sglang/commit/86eef81ba8eaae7bd9ec2f7a3e9b0d8e9d2684e3) removes the unused activation tag check and keeps the separate route copy checks. The EP8 core selection now checks compatibility before setting the 28-core override. DeepGEMM [checks both packed tensors against the output device](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/apis/mega_moe.hpp#L165-L174).

- **This PR alone, EP8.** On eight 28-core 950DT devices with DeepGEMM-Ascend `ee7cdcca806a`, copied and borrowed routes both matched the BF16 reference exactly for `[4097, 4096, 1025, 1, 0, 33, 257, 2048]` rows. Shifting the six expert IDs by 48 changed the expected 12 columns on every rank. Restoring the routes restored the original result.
- **Unit checks.** CPU and Ascend each passed 54 tests and 8 subtests on this PR. A separate CPU run passed 61 shared MoE and model tests with 37 subtests.
- **Integration.** All 120 simulated squash orders with #61681, #63242, #63366 and #63445 on main `7befe72e` yielded tree `e3aa88ff`. CPU and Ascend each passed 57 MoE tests and 8 subtests. The Top-32 softmax check on this tree includes #63445. The device checks use synthetic inputs. Model scores and throughput below are historical.

[Reproduction](https://github.com/AkiYangDev/sglang/blob/8035d0c2448d0e182be02b7dd4355a94d346bd62/README.md) · [EP8](https://github.com/AkiYangDev/sglang/blob/8035d0c2448d0e182be02b7dd4355a94d346bd62/ep.log) · [CPU](https://github.com/AkiYangDev/sglang/blob/8035d0c2448d0e182be02b7dd4355a94d346bd62/cpu.log) · [Ascend and Top-32](https://github.com/AkiYangDev/sglang/blob/8035d0c2448d0e182be02b7dd4355a94d346bd62/npu.log) · [SHA-256](https://github.com/AkiYangDev/sglang/blob/8035d0c2448d0e182be02b7dd4355a94d346bd62/SHA256SUMS)

![Terminal excerpts from saved EP8, unit and Top-32 logs](https://raw.githubusercontent.com/AkiYangDev/sglang/8035d0c2448d0e182be02b7dd4355a94d346bd62/validation.png)


</details>

### Shared FFN dispatch at `b4039dd3`

The [model change](https://github.com/sgl-project/sglang/commit/b4039dd3c9ba6da9a38e082822a88c521732bdb5) keeps the original stream and event operations together. [AscendOps validation](https://github.com/sgl-project/sglang/blob/b4039dd3c9ba6da9a38e082822a88c521732bdb5/python/sglang/srt/arg_groups/moe_hook.py#L514-L518) already limits that backend to NPU. The model checks the selected backend before accessing its dispatcher.

- The shared MoE and DeepSeek V4 CPU suites passed 61 tests and 37 subtests. The Ascend environment passed 54 MoE unit tests and 8 subtests.
- A CPU probe compared `17437524` and `b4039dd3`. The outputs and call order matched across 36 cases covering separate and fused experts, idle ranks, scaling policies and simulated stream waits.
- All 120 simulated squash orders with #61681, #63242, #63366 and #63445 on `b57aaa8a` gave tree `566e11d9`. The combined CPU suite passed 57 tests and 8 subtests. Its separate probe passed 72 cases including simulated MegaGate hits and fallbacks. The probes use stub experts and simulated streams. No new GPU execution, model accuracy or throughput results are claimed.

[Commands, probes and logs](https://github.com/AkiYangDev/sglang/blob/f4ff93573cd262ffc8ad68564d69d49d89b316b6/README.md) · [Terminal replay of the saved logs](https://raw.githubusercontent.com/AkiYangDev/sglang/f4ff93573cd262ffc8ad68564d69d49d89b316b6/guard.png)

### Validation after the split at `17437524`

The [split commit](https://github.com/sgl-project/sglang/commit/1743752499a1da902db8f5149f5a5958f7853d6f) only removes the plain softmax change and its regression. On Ascend 950DT the three MoE unit files passed 54 tests and 8 subtests on this head alone and again with #63445. [Terminal output and test logs](https://github.com/AkiYangDev/sglang/blob/500427ac1cf080d47c45f68c516adb48320d02ff/README.md)

On `b57aaa8a`, combining this PR with #63445 in either order produced the same tree as the pre-split revision on that base. All 120 simulated squash orders with #61681 `542ee852`, #63242 `0d88ae6d` and #63366 `df573ba5` also produced a single tree. The EP8 and model results below predate this split.

### Validation before the split at `b1ed2e07`

That revision included #63113 `3e229b02`, the CLI example from `062d010a` and main `6fa9e832`. On both `342e64dd` and `b57aaa8a`, all 24 simulated squash orders with #61681 `542ee852`, #63242 `0d88ae6d` and #63366 `df573ba5` produced one tree per base. The stacked unit tests used main `342e64dd` and `python/sglang` tree `6e0fa442`.

| Checkout | CPU | Ascend environment |
| --- | --- | --- |
| #63114 alone, three MoE unit files | 54 passed, 8 subtests | 54 passed, 8 subtests |
| Four PRs, including the attention backend tests | 195 passed, 37 subtests | 195 passed, 37 subtests |
| Four PRs, shared MoE regression suite | 58 passed, 31 subtests | Unmeasured |

**Default CANN path.** In a CPU container without `deep_gemm`, both omitted and explicit `cann` providers dispatched prefill and decode without loading the adapter. The check rejected four invalid configurations. This exercises dispatch with injected runtime settings. The earlier native CANN serving run appears below.

**Capacity and scaling checks on CPU.** With injected runtime settings and a stub provider, the dispatcher accepted 640 rows and rejected 641 whether the busiest rank was local or remote. The probe covered dedicated, mixed and switchable workers, automatic request sizing and disabled chunking. A model-level check with stub experts exercised both idle and active ranks and verified the unfused scaling path.

**EP8 device result on #63114 alone.** Eight 28-core 950DT devices ran the dispatcher, weight packing, activation quantization and MegaMoE collective with DeepGEMM-Ascend `ee7cdcca806a`. The probe injected scheduler metadata and assigned each of the 384 synthetic experts a distinct output column. Both copied routes and writes to borrowed slots matched the BF16 reference exactly for `[4097, 4096, 1025, 1, 0, 33, 257, 2048]` rows. The same workspace handled 1 and 288 rows per rank.

**Negative control.** Shifting the six IDs by 48 changed exactly 12 columns per rank. The output matched the shifted reference and matched the original again after restoring the routes. This host uses `DG_EP8_NETWORK_LAYER_INDEX=0` for UBMEM. The original 32-core timeout remains unverified on this head. The GPQA and serving results below come from earlier checkouts.

[Probe and reproduction](https://github.com/AkiYangDev/sglang/blob/ef3977842eb9623e5976ffe8b3b15edaca93379e/README.md) · [EP8](https://github.com/AkiYangDev/sglang/blob/ef3977842eb9623e5976ffe8b3b15edaca93379e/ep.log) · [Capacity, scaling and CANN](https://github.com/AkiYangDev/sglang/blob/ef3977842eb9623e5976ffe8b3b15edaca93379e/smoke.log) · [CPU](https://github.com/AkiYangDev/sglang/blob/ef3977842eb9623e5976ffe8b3b15edaca93379e/cpu.log) · [Ascend](https://github.com/AkiYangDev/sglang/blob/ef3977842eb9623e5976ffe8b3b15edaca93379e/npu.log) · [SHA-256](https://github.com/AkiYangDev/sglang/blob/ef3977842eb9623e5976ffe8b3b15edaca93379e/SHA256SUMS)

The terminal screenshot shows excerpts from the saved logs after the tests.

![EP8 exact matches, default dispatch and unit test counts](https://raw.githubusercontent.com/AkiYangDev/sglang/ef3977842eb9623e5976ffe8b3b15edaca93379e/validation.png)

### Historical benchmark checkout

[Earlier revisions, checkout commands and validation logs](https://github.com/AkiYangDev/sglang/blob/43dd0db0a4a929ae948ce6378960f70c1e50fb83/historical.md) for the separate adapter and integration PRs used below.

### GPQA Diamond with both optimizations enabled

The [four-PR run](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/gpqa.log) used #61681 `16ce4008`, #63113 `3e229b02`, #63114 `57193323` and #63242 `6b1335e6` without #63338. The runtime tree was `29d2f97b`. On Flash 1214 with TP8, attention DP8, EP8 and DeepGEMM-Ascend `e6f54c1`, sgl-eval scored **185/198 (93.43%)**. All 198 requests returned HTTP 200 and stopped within the token limit. Two answers could not be parsed and count as incorrect. We ran one sample per question with both optimizations enabled. There was no paired CANN run at these revisions.

**Terminal replay of the four-PR run (`29d2f97b`).** This screenshot was taken after the evaluation. The first command displays the original sgl-eval log. The second shows the matching audit excerpt with the count of correct answers.

![GPQA Diamond on 29d2f97b with both DeepGEMM options enabled, 185 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/terminal.png)

[Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/audit.txt) · [Per-question outcomes](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/outcomes.csv) · [SHA-256](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/SHA256SUMS) · [Verify the counts](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/verify.py)

<details>
<summary>Earlier correctness checks, CANN comparisons and GPQA runs on previous revisions</summary>

### Previous revision

At `15a634d4`, the standalone MoE tests passed **54 tests and 8 subtests**. With #61681 `8a8549ed`, #63242 `5a83df43` and #63113 `c66178a1` (`python/sglang` tree `c2c83975`), the four NPU unit files passed **197 tests and 42 subtests**. Both checkouts ran in the Ascend environment and separately with CPU stubs. A 950DT device check covered direct output pointers, both scaling choices, static mapping and fallback for dynamic mapping and expert recording. All 24 simulated squash orders on `6d1222c9` produced the same tree.


### Direct writes and shared scaling

On the [four-PR checkout](https://github.com/AkiYangDev/sglang/tree/485b64401526053d46e0fcb7d9f22091407df880) (`python/sglang` tree `90c5d2d4`), the provider received physical IDs directly for both identity and reversed static placement. Dynamic placement and recording disabled direct writes.

The NPU probe used a routed factor of **2.5** and checked that the returned tensors pointed into the supplied slots. A separate CPU probe used the same two scaling policies with a reference gate and a simulated expert operator. It passed the borrowed views through the adapter’s `_run_tile`.

| Policy | Weight sum on NPU | Combine setting | CPU result for routed 3, shared 7 |
| --- | ---: | --- | ---: |
| Scale after the routed sum | 0.99999994 | `shared_routed_post_scale=2.5` | 14.5 |
| Scale in Top-K | 2.49999976 | Argument omitted | 14.5 |

Terminal replay of the NPU and CPU scaling checks.

![Direct slot sums on NPU and routed outputs on CPU](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/scaling.png)

[Device probe](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/boundary.py) · [Device output](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/device.txt) · [CPU probe](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/verify.py) · [CPU output](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/cpu.txt) · [Reviewer discussion](https://github.com/sgl-project/sglang/pull/61681#discussion_r5099356828)

### Reproduce the earlier accuracy checkout

Start with a clean checkout. The revisions below share main revision `60a088a3` through the routing branches. At those revisions #63242 carried both the visual fallback and CANN padding. The current visual fallback is in #61681.

```bash
set -e
routing=e224c2062a710ae1b1712406a89f122922442ed2
gate=b1279cbbb259914ce8231b099e69c7a2bce0ec8e
adapter=c66178a1d9d5a3052f1ba07d30c426adf6c8f642
integration=f27fa780cfc1c1c163f02b814a7042bd7344c026
git fetch --no-tags https://github.com/sgl-project/sglang.git "$routing" "$gate" "$adapter" "$integration"
git switch -c ascend-review-combined "$gate"
git merge --no-edit --no-ff "$routing"
git merge --no-edit --no-ff "$adapter"
git merge --no-edit --no-ff "$integration"
git diff --check 60a088a3603a48600f3e48961ab4182fe9b5d9c7 HEAD
test "$(git rev-parse HEAD:python/sglang)" = 90c5d2d414b761dbf7d47ddd48697bd05dfdb0a0
```

The checkout starts with #61681. In a separate merge check on upstream `95d5f4ad`, squashing #61681 first and applying the other three PRs in all six orders gave the same tree.

- **Ascend environment.** The standalone MoE suite passed 54 tests and 8 subtests. In the combined checkout, the four NPU unit files passed 197 tests and 42 subtests. [Output](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/unit-tests.txt)
- **Linux CPU.** 57 shared MoE tests passed and `extra-a-test-npu` passed all 100 files. The [earlier default-provider smoke test](https://github.com/sgl-project/sglang/pull/63114#issuecomment-8217538895) ran without DeepGEMM installed and used simulated device calls.

```bash
python3 -m pytest -q --confcutdir=test/registered/unit test/registered/unit/npu/moe/test_ascend_ops.py \
    test/registered/unit/npu/moe/test_a5_megamoe_workspace.py \
    test/registered/unit/npu/moe/test_npu_topk.py \
    test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
```

<details>
<summary>Shared MoE regression commands</summary>

```bash
python3 -m pytest -q --confcutdir=test/registered/unit test/registered/unit/layers/moe/test_mega_moe_deepgemm_api.py \
    test/registered/unit/layers/moe/test_mega_moe_dsv4_router.py \
    test/registered/unit/layers/moe/test_aiter_megamoe_rank_sync.py
```

</details>

### Earlier GPQA Diamond results before the single-launch change

These runs used the previous revisions. They do not measure the single-launch change.

| Expert provider | MegaGate | Correct | Valid choices | HTTP errors / truncations |
| --- | --- | ---: | ---: | ---: |
| CANN | Off | **183/198 (92.42%)** | 198 | 0 / 0 |
| CANN | On | **182/198 (91.92%)** | 198 | 0 / 0 |
| DeepGEMM | On | **182/198 (91.92%)** | 198 | 0 / 0 |

With MegaGate enabled, switching from CANN to DeepGEMM changed 4 answers from correct to incorrect and 4 from incorrect to correct. The change includes shared FFN fusion. With one sample per question at temperature 1, these counts describe this run only. The [fixed-CANN comparison](https://github.com/sgl-project/sglang/pull/61681#gpqa-diamond-with-cann-experts-held-fixed) isolates the router.

All three runs used SGLang #61681 `b1279cbb`, #63242 `e224c206`, #63113 `c66178a1` and #63114 `f27fa780` (`python/sglang` tree `90c5d2d4`). The server ran DeepSeek V4.1 Flash-1214 on the same eight NPUs with TP8, EP8, attention DP8, eager prefill and full decode graphs. Each run used sgl-eval 0.1.3, 198 questions, 128 threads, thinking at maximum reasoning effort, temperature 1, top-p 1 and a 125,000-token limit. All three servers reported a capacity of 2,228,224 tokens. We excluded an earlier CANN baseline (186/198) because the server capped it at 201,600 tokens. The server seed was 61681 with no per-request seed. `DG_MEGA_GATE_CANN_COMPAT` was unset. The `e6f54c1` wheel predates that option.

**Terminal replays for `90c5d2d4`.** These screenshots show the original evaluator logs and audit excerpts opened after each run. [Paired outcomes for all 198 questions](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/paired.csv) · [Verify the counts](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/verify.py)

**CANN, MegaGate off · 183/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann4/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann4/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann4/audit.txt)

![90c5d2d4 GPQA Diamond, CANN, MegaGate off, 183 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann4/terminal.png)

**CANN, MegaGate on · 182/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann3/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann3/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann3/audit.txt)

![90c5d2d4 GPQA Diamond, CANN, MegaGate on, 182 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/cann3/terminal.png)

**DeepGEMM, MegaGate on · 182/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/full5/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/full5/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/full5/audit.txt)

![90c5d2d4 GPQA Diamond, DeepGEMM, MegaGate on, 182 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/90c5d2d4/full5/terminal.png)

<details>
<summary>Previous four-PR checkout at dadc3af5</summary>

| Expert provider | MegaGate | Correct | Valid choices | HTTP errors / truncations |
| --- | --- | ---: | ---: | ---: |
| CANN | Off | **186/198 (93.94%)** | 198 | 0 / 0 |
| CANN | On | **185/198 (93.43%)** | 197 | 0 / 0 |
| DeepGEMM | On | **182/198 (91.92%)** | 197 | 0 / 0 |

With MegaGate enabled, changing the provider from CANN to DeepGEMM changed seven answers from right to wrong and four from wrong to right. This includes the shared FFN integration. The comparison uses a single sample per question. See [the CANN-only routing comparison](https://github.com/sgl-project/sglang/pull/61681#gpqa-diamond-with-cann-experts-held-fixed) for the isolated gate result.

All three runs used the earlier four-PR revisions (#61681 `967e2522`, #63242 `b9d5821e`, #63113 `80f864dc`, #63114 `eaec1081`) (`python/sglang` tree `dadc3af5`). DeepSeek V4.1 Flash-1214 ran on eight NPUs with TP8, EP8, attention DP8, eager prefill and full decode graphs. Each run used sgl-eval 0.1.3, 198 GPQA Diamond questions, one sample per question, 128 threads, thinking at maximum reasoning effort, temperature 1, top-p 1 and a 125,000-token limit. The server seed was 61681 with no per-request seed. `DG_MEGA_GATE_CANN_COMPAT` was unset. The `e6f54c1` wheel predates that option.

**Terminal replays for `dadc3af5`.** These screenshots show the original evaluator logs and audit excerpts opened after each run. [Paired outcomes for all 198 questions](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/paired.csv) · [Verify the counts](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/verify.py)

**CANN, MegaGate off · 186/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/audit.txt)

![dadc3af5 GPQA Diamond, CANN, MegaGate off, 186 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/terminal.png)

**CANN, MegaGate on · 185/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/audit.txt)

![dadc3af5 GPQA Diamond, CANN, MegaGate on, 185 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/terminal.png)

**DeepGEMM, MegaGate on · 182/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/audit.txt)

![dadc3af5 GPQA Diamond, DeepGEMM, MegaGate on, 182 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/terminal.png)

</details>

**EP8 output agreement on the split PRs.** With the regular router, switching from CANN to DeepGEMM preserved the full output of **576/576** requests. With MegaGate enabled, the two providers also matched each other on **576/576**. Changing the router changed outputs. For 256/128, the regular and fused routers matched on 168/192 first tokens and 20/192 complete sequences. These are greedy token comparisons, not task accuracy scores. [Paired checks](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/matches.csv) · [Same-input routing experiment](https://github.com/AkiYangDev/sglang/issues/105)

**EP8 tile boundary.** On the measured four-PR tree (`90c5d2d4`), the first call used `[4097, 4096, 1025, 1, 0, 33, 257, 2048]` rows across eight ranks. All outputs matched the BF16 reference exactly, including the empty result. Two repeats and uniform batches of 1, 4,096, 4,097 and 8,192 rows also matched. The [probe](https://github.com/AkiYangDev/sglang/blob/8cdd0f8dc08fe0a56042e672a8353da3f5d18e76/ep8.py) uses synthetic weights, a 4,096-row workspace and general Combine.

**Native CANN default.** In a fresh container without `deep_gemm`, we omitted the provider and disabled MegaGate. The server selected CANN, captured decode graphs on all eight ranks and returned two nonempty HTTP 200 responses of eight tokens each. [Output](https://github.com/AkiYangDev/sglang/blob/8cdd0f8dc08fe0a56042e672a8353da3f5d18e76/default-cann.txt)

Terminal replay of the saved [EP8 checks](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/ep8.txt) and [default CANN smoke test](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/default-cann.txt).

![EP8 and default CANN results](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/native.png)

**Earlier timeout.** The earlier `e53bcc19` / `20b30fcb` / `1f0702d8` run on a 32-core host timed out waiting for rank 0 at 4,097 rows. A separate run passed all five layouts but used an experimental activation path. In that run rank 0 entered the first staged call 7.1 seconds after its peers. The subsequent probe on that four-PR tree did not reproduce the timeout. The single-launch revision also completed the 4,097-row test on a separate 32-core host. The original cause remains unconfirmed.


**Terminal captured during evaluation · `2ac06d25` with both options enabled.** This separate run scored 184/198. It predates the three-way comparison above.

![sgl-eval GPQA Diamond terminal output for the combined path](https://raw.githubusercontent.com/AkiYangDev/sglang/93e3871d2f48375064285cde584b385ee219a275/gpqa-2ac06d25.png)

</details>
