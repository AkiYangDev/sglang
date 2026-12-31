# Review history for SGLang #61681

This snapshot preserves earlier experiments, screenshots, commands and review notes. The [current PR](https://github.com/sgl-project/sglang/pull/61681) identifies the results for each revision.

## Motivation

DeepSeek V4.1 first selects experts for each token, then runs those experts. **MegaGate fuses the router projection and Top-K selection on NPU.** This PR can land on its own and keeps CANN as the default for expert execution. It also fixes the attention graph warmup that exposed NaNs to the fused gate.

MegaGate is **off by default**. On eligible AscendOps layers, enable it with a [DeepGEMM build exporting `bf16_mega_gate`](https://github.com/AkiYangDev/DeepGEMM-Ascend/tree/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3) and set the flag before starting the server.

```bash
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
```

Unset it or use `0` to restore ordinary routing. Earlier comparisons with CANN experts held fixed showed higher prefill throughput and a small decode slowdown. **Greedy outputs can change.** The accuracy section separates routing differences from graph replay differences.

## Modifications

### How routing and expert execution fit together

The router returns **expert IDs and weights** for each token. The expert provider consumes those routes, runs the experts and combines their outputs. Either router can feed either provider.

| PR | What it changes | When it matters |
| --- | --- | --- |
| [#61681](https://github.com/sgl-project/sglang/pull/61681) · MegaGate (this PR) | Produces IDs and weights in one fused call on eligible layers. Falls back to the regular gate and Top-K otherwise. | Works with the existing CANN experts. Eligible text layers work with this PR alone. |
| [#63366](https://github.com/sgl-project/sglang/pull/63366) · Visual routing | Selects the text or image bias per token in ordinary prefill and supplies the image mask that MegaGate uses. | Works independently with CANN Top-K. With #61681, an image token keeps its visual bias even when a larger batch triggers fallback. |
| [#63242](https://github.com/sgl-project/sglang/pull/63242) · CANN dispatch | Spreads zero-weight padding across physical expert shards during input preparation. CANN counts these IDs when sizing transfers. | Independent fix for CANN experts. Applies to routes from either router. |
| [#63114](https://github.com/sgl-project/sglang/pull/63114) · DeepGEMM MegaMoE | Includes the adapter and AscendOps integration. The adapter packs weights and provides route slots. MegaMoE combines routed experts and the shared FFN in one call. | Works with either router. Includes the provider originally proposed in #63113. |

**The two switches are independent.** The environment variable above selects the router. With #63114 installed, [the AscendOps launch configuration](https://github.com/sgl-project/sglang/pull/63114#how-to-enable-it) selects the expert provider. For a fixed prefill or decode worker, set `fused_op` for the phase it serves. Workers that serve both phases or can switch roles need `fused_op` for both. The [provider configuration](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/layers/moe/utils.py#L190-L218) sets the other phase to the same mode for warmup on fixed-role workers.

| `SGLANG_OPT_DEEPGEMM_MEGA_GATE` | `fused_op_provider` | Execution on an eligible layer |
| --- | --- | --- |
| Unset or `0` | Default (`cann`) | Regular gate and Top-K → CANN experts |
| `1` | Default (`cann`) | MegaGate → CANN experts |
| Unset or `0` | `deepgemm` | Regular gate and Top-K → DeepGEMM MegaMoE |
| `1` | `deepgemm` | MegaGate → DeepGEMM MegaMoE, with direct writes when supported |

For example, with both optimizations enabled, a batch that exceeds the MegaGate row limit but fits the expert workspace uses regular routing and the **same DeepGEMM provider**. If only direct writes are unavailable, MegaGate can still return the routes in intermediate tensors.

### Files changed in this PR

[Compare `205a2b87` → `f79378d8`](https://github.com/sgl-project/sglang/compare/205a2b87295e8b4ad5de8e5d9a284c895e59130d...f79378d868e17ded79a4d0465c6e31631d42b5a3) · 7 files · +367 / −67

| File | Change and reason |
| --- | --- |
| [`models/deepseek_v2.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/models/deepseek_v2.py#L1928-L1966) | Try MegaGate before launching the shared FFN. On fallback, pass checkpoint IDs to hash layers. The gate projection still precedes the shared FFN, and Top-K still follows it. Empty ranks retain their empty routing output. |
| [`layers/moe/mega_gate.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/layers/moe/mega_gate.py#L200-L342) | Share hash lookup, placement maps, the kernel call and routing simulation. Platform selection stays with the caller. SAIL keeps its decode and verification checks. The GPU caller keeps its mask cache and its existing scaling rule for direct writes. |
| [`npu/moe/mega_gate.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/hardware_backend/npu/moe/mega_gate.py) | Check arch35 and the optional kernel, prepare masks and select output slots. Return standard Top-K output directly, with zero rows of logits. Hash routes may repeat expert IDs, so they skip the distinct-ID fast path. AscendOps passes `scale_in_gate` independently of the destination buffer so Combine can apply any remaining scale. Capture sees logical IDs before placement. The recorder sees physical IDs. DeepGEMM ignores masked routes even when direct writes are unavailable. |
| [`npu/moe/mega_moe.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L557-L639) | Share valid-row masks across MoE layers. Bucket index buffers by capacity, isolate graph capture and wrap padding IDs across narrow expert shards. |
| [`npu/moe/test_npu_topk.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/test/registered/unit/npu/moe/test_npu_topk.py#L63-L111) | Check that the gate writes into both borrowed slots and applies a factor of 2.5 only when Top-K owns scaling. This regression moved from #63114. |
| [`npu/attention/ascend_dsv4_backend.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2964-L2975) | Copy the generated MQSMLA schedule into the persistent buffer on allocation and reuse. Both [prefill admission checks](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3529-L3555) compare against the allocated KV capacity. |
| [`npu/attention/test_npu_dsv41_low_ratio_backend.py`](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L1410-L1434) | Exercise schedule contents and stable addresses for window, C1 and C2 tables. The admission tests cover the KV limit and an over-capacity request. |

### Router selection and fallback

The gate needs an eligible BF16 V4.1 layer on arch35 and contiguous input. Prefill, decode and target verification can use it. Unsupported configurations, deterministic execution and draft extend keep the regular path. The default per-rank limit for CANN experts is 8,192 rows. When no explicit limit is set, the DeepGEMM provider can accommodate more rows up to its scheduler-sized workspace capacity. The [kernel limit of 1,048,576 rows](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/b37634a2fee9567dc848fe8677db053468304c21/deep_gemm/include/deep_gemm/layout/mega_gate.hpp#L7) always applies.

Hash layers use checkpoint routes. Without #63366, non-hash visual prefill stays on ordinary CANN Top-K at every size. With #63366, both routers select the bias per token. The fused gate reads the device mask without waiting for a host flag.

Direct writes require provider slots and either no expert remapping or static placement. Non-hash route capture and simulation, plus expert distribution recording on either path, use intermediate tensors to inspect or modify the routes.

### Padding and expert placement

A zero routing weight removes the expert’s contribution to the output. [AllToAllV still counts the expert ID](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L699-L740) when it sizes transfers. Choosing placeholder IDs before expert load balancing (EPLB) can send every rank’s padding to one peer.

| Consumer | IDs for live rows | Padding |
| --- | --- | --- |
| Routed-expert capture, when enabled for non-hash layers | Logical IDs before placement | Keep `-1` |
| Expert distribution recorder | Physical IDs after placement | Exclude with `-1` |
| CANN AllGather, AllToAllV and MC2 | Physical IDs | Use valid placeholders after placement. Wrap across shards when Top-K exceeds the local expert count. |
| CANN `fused_op` with #63242 | Physical IDs | Assign placeholders during input preparation in both paths. |
| DeepGEMM with #63114 | Physical IDs | Keep `-1` with zero weight for both staged and direct writes. |

[Staged DeepGEMM routing](https://github.com/sgl-project/sglang/blob/f79378d868e17ded79a4d0465c6e31631d42b5a3/python/sglang/srt/hardware_backend/npu/moe/mega_gate.py#L67-L101) can use the gate’s masked IDs directly. A placement table needs a valid lookup index, so the router temporarily uses zero on masked rows and restores `-1` after the lookup.

**CANN scope.** With #61681 alone, the gate supplies valid padding IDs, but the existing CANN slow path can replace them with the same first K IDs on every rank. Hash routes can repeat expert IDs and must take that path. [#63242](https://github.com/sgl-project/sglang/blob/6208306c08a09e003cf3662428aa4f0dd67b5101/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L368-L389) distributes padding at the final preparation step for either router.

Writing directly into provider slots does not change where the routed scaling factor is applied. With CANN, the model applies any remaining scale. The [provider check](https://github.com/sgl-project/sglang/pull/63114#standalone-pr-at-84d96591) covers the path where Combine adds the shared FFN.

### Graph warmup and prefill admission

During decode graph warmup, NaNs in the attention output reached MegaGate and tripped its finite-input check. MQSMLA [writes zero for an empty query](https://github.com/sgl-project/sgl-kernel-npu/blob/a0e524c0c16e0558c3ec17165c33eddfd8bdb5ea/python/sgl_kernel_npu/sgl_kernel_npu/implementation/cannbot-dsl/attention/mixed_quant_sparse_flash_mla.py#L1426-L1439) only when a core owns that row. Graph setup computed the schedule but kept only its shape. An all-zero table assigned no rows to any core.

The fix seeds each capture bucket with the actual schedule and keeps the buffer address stable. Empty queries now have an owner that writes zeros. The attention output can still use `torch.empty`, and the gate keeps its finite-input check.

**Before the fix, layer 2.** The diagnostic output shows NaNs before projection and at the router input. [Log excerpts](https://github.com/AkiYangDev/sglang/blob/22a1fea1cffde62692a63488bab8487292f46b9a/probe.txt)

Terminal replay of the saved layer 2 diagnostic excerpt.

![Layer 2 attention and gate NaN counts](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/probe.png)

## Accuracy Tests

### Routing checks

**Revision `f79378d8` on main `205a2b87`.** The integration checkout adds #63114 `84d96591`, #63242 `6208306c`, #63366 `bf025ef4` and #63445 `23f8b416`. In `deepseek_v2.py`, the combined build tries MegaGate before the regular projection and keeps the provider’s guard against launching the shared FFN separately. The combined `python/sglang` tree is `080553899891c43e9322ea7317e29ca0c501c6dc`.

| Checkout | CPU MoE and attention | 950DT MoE and attention | Additional CPU shared MoE tests |
| --- | ---: | ---: | ---: |
| #61681 alone | 190 + 37 subtests | 195 + 37 subtests | 68 + 39 subtests |
| Five PRs | 195 + 37 subtests | 200 + 37 subtests | 68 + 39 subtests |

The device suite also runs `test_npu_routing.py`, which imports `torch_npu`. The additional CPU suite covers shared experts, the DeepGEMM API, DSV4 routing and rank synchronization.

- **One 950DT, 28 cores.** The five-PR build matched CANN exactly for all Top-6 IDs and weights at 13 sizes between 1 and 2,048 rows with `DG_MEGA_GATE_CANN_COMPAT=1`. A separate 128-row probe varied the live count across 97, 128, 71, 0 and 127. Both ordinary and hash gates returned `-1` and zero weight on masked rows. The staged ID check used a stand-in provider and recorder, both with and without a reversed static placement map.
- **Staged routing on CPU.** Across 180 cases with no mapping, static placement or dynamic placement, active IDs matched the previous revision. CANN IDs were unchanged. For masked DeepGEMM routes without placement, finalization now makes zero `torch.where` calls instead of one. This check counts operations.
- **CPU dispatch simulation.** With 384 experts, Top-6, one live row and three padded rows per rank, the standalone CANN hash path sent all 144 padding assignments to rank 0 at EP8. Adding #63242 gave 18 per rank at EP8, EP64 and EP128 for both hash and ordinary routing. Active IDs and weights were unchanged. These are destinations at the operator input. No communication timing was collected.
- **Shared entry point.** CPU branch checks matched main for all 3,456 GPU and SAIL cases and checked 1,728 NPU limit overrides. These exercised selection logic without GPU or SAIL hardware.

<details>
<summary>Earlier routing checks on prior revisions</summary>

Standalone and with all five PRs, a CPU check with a stubbed kernel verified that the fused entry point preserves the weight and ID tensors, returns empty logits, sets the dispatch flag for ordinary and hash routing, and leaves it untouched on fallback.

On CPU, I compared both CANN input paths against the old padding rule for all ranks at EP8, EP64 and EP128. Each batch had eight rows with 0, 5 or 8 live rows. All 600 cases preserved the final IDs and zeroed padded activations. Another 288 simulated cases varied the dispatch mode, graph scope, provider, hash routing, placement and recording.

A separate comparison against `60a088a3` matched all 1,280 cases for the shared router. It varied hash and visual inputs, placement, padding, capture, simulation, output buffers and scaling. The kernel and downstream Top-K postprocessing were stubbed. This checks routing decisions and arguments without measuring CUDA execution or performance.

The five-PR CPU checkout also passed 58 shared MoE tests and 31 subtests. All 120 simulated squash orders of the five PRs on `e074dbe4` produced the same tree.

**Earlier device checks** used #61681 `3c88fbe5` and, for the combined runs, #63242 `fa0dc757`. The standalone, four-PR and five-PR suites passed 190, 194 and 195 tests respectively, each with 37 subtests.

On one 950DT NPU, #61681 alone kept visual-bias prefill on CANN at 2,048, 2,049, 8,192 and 8,193 rows. Text layers without visual bias used MegaGate through 8,192 rows and fell back at 8,193.

The five-PR checkout selected the same active experts at 8,192 rows with MegaGate and 8,193 with ordinary CANN routing. With opposite biases and zero logits, the first text row chose IDs 0 through 5 and the image row chose 383 through 378. At 2,048, 2,049 and 8,192 rows, fused and ordinary weights agreed within `atol=rtol=1e-5`.

With a stand-in provider and the real MegaGate kernel, the four- and five-PR checkouts wrote into the supplied slots. Active weights summed to 1 when the caller owned scaling and 2.5 when the gate owned it. Both checks exercised static expert remapping.

</details>

### GPQA Diamond at `f79378d8` with both fusions

**185/198 (93.43%)** on DeepSeek V4.1 Flash-1214, with MegaGate and DeepGEMM MegaMoE enabled. All 198 questions returned HTTP 200. The evaluator recorded 198 normal stops, 0 token-limit stops and 198 parsed choices. The request window was 884.40 seconds.

The [five-PR checkout and launch commands](https://github.com/AkiYangDev/sglang/tree/54b3dc97622f99e2b22c92f61c64f9ac8369b420) use eight 28-core 950DT NPUs with CANN 9.3.0.P250, TP8, EP8 and attention DP8. Language only, eager prefill, full decode graphs and 393,216 KV tokens. Both phases use `fused_op` with the DeepGEMM provider. The JIT cache confirms [compatibility mode](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/mega_gate.txt) and [one shared expert with post-scale 1.5](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/mega_moe.txt). The server captured decode graphs on all eight ranks.

sgl-eval 0.1.3 ran one sample per question with 128 threads, maximum reasoning effort, temperature 1, top-p 1 and a 125,000-token cap. The server seed was 61681. No per-request seed was set. This test exercises the combined text path. It does not measure visual routing or breakable prefill replay.

![Live sgl-eval terminal at completion](https://raw.githubusercontent.com/AkiYangDev/sglang/54b3dc97622f99e2b22c92f61c64f9ac8369b420/full81.png)

[Original terminal stream](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/full81-metrics.json) · [Server settings and response counts](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/full81-server.json) · [Unit test excerpts](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/npufinal.log)

The [previous five-PR run](https://github.com/AkiYangDev/sglang/tree/43dd0db0a4a929ae948ce6378960f70c1e50fb83) scored 183/198 on the same questions with matching generation and serving settings. [Paired results](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/paired.csv) show 5 changes from incorrect to correct and 3 from correct to incorrect. Both the base and the MegaGate revision changed. Each run sampled once per question at temperature 1 without request seeds. This comparison cannot establish a causal accuracy change or measure the effect of the router in isolation.

**Merge order.** The [standalone diff](https://github.com/sgl-project/sglang/pull/61681/files) applies to `205a2b87`. If #63114 lands first, the [follow-up patch](https://github.com/AkiYangDev/sglang/blob/54b3dc97622f99e2b22c92f61c64f9ac8369b420/after-63114.patch) keeps the shared FFN guard next to the router call. Using that patch, all 60 simulated squash orders with #63114 before #61681 produced the same integration tree.

The following results use the historical revisions identified with each experiment.

<details>
<summary>Earlier accuracy runs, compatibility limits and graph replay evidence</summary>

### Earlier GPQA Diamond run with both fusions (`29d2f97b`)

**185/198 correct (93.43%)** on DeepSeek V4.1 Flash-1214. All 198 unique questions returned HTTP 200 and finished with `stop`. Of those, 196 had a parsed choice. Both unparsed answers count as incorrect. No request reached the token limit. This single run checks the integrated path. It cannot isolate the effect of MegaGate.

The tested checkout combined this PR `16ce4008`, #63242 `6b1335e6`, and the single-call candidates for #63113 `3e229b02` and #63114 `57193323` (`python/sglang` tree `29d2f97b`). It excluded #63338. The two provider commits were local candidates at test time.

Eight 950DT NPUs, TP8/EP8/attention DP8, language only, eager prefill, full decode graphs, 2,228,224-token capacity and DeepGEMM `e6f54c1`. Both phases used `fused_op` with `fused_op_provider=deepgemm`, `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1` and `DG_MEGA_GATE_CANN_COMPAT` unset. sgl-eval 0.1.3 ran 198 questions once each with 128 threads, maximum reasoning effort, temperature 1, top-p 1 and a 125,000-token cap. Server seed 61681, no per-request seed. The request window was 980.47 seconds.

**Terminal replay of the four-PR run (`29d2f97b`).** This screenshot was taken after the evaluation. The first command displays the original sgl-eval log. The second shows the matching audit excerpt with the count of correct answers.

![GPQA Diamond on 29d2f97b with both DeepGEMM options enabled, 185 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/terminal.png)

[Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/full4/audit.txt) · [Per-question outcomes](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/29d2f97b/outcomes.csv) · [SHA-256](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/SHA256SUMS) · [Verify the counts](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/verify.py)

### Earlier test logs

At [`b1279cbb`](https://github.com/AkiYangDev/sglang/blob/8b2c45b53df49f29ad2751728623767bb2ea446c/unit-tests.txt), the following files passed **189 tests and 37 subtests** in the Ascend environment and separately with CPU stubs. The [four-PR checkout](https://github.com/AkiYangDev/sglang/tree/485b64401526053d46e0fcb7d9f22091407df880) (`python/sglang` tree `90c5d2d4`) passed **197 tests and 42 subtests**. [Unit output](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/unit-tests.txt)

```bash
python3 -m pytest -q --confcutdir=test/registered/unit test/registered/unit/npu/moe/test_ascend_ops.py \
    test/registered/unit/npu/moe/test_a5_megamoe_workspace.py \
    test/registered/unit/npu/moe/test_npu_topk.py \
    test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py
```

On one NPU with DeepGEMM `e6f54c1`, the combined tree used BF16 inputs, zero logits, hidden size 5,120, 384 experts, Top-6, opposite text and image biases and two padding rows. All live IDs matched ordinary Top-K at **2,048, 2,049 and 8,192 rows**. Weights matched within `atol=rtol=1e-5`. At **8,193** the gate declined and the regular path selected the expected experts.

Terminal replay of the device log, filtered to the row boundary checks.

![Routing at 2048, 2049, 8192 and 8193 rows per rank](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/boundary.png)

[Probe](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/boundary.py) · [Output](https://github.com/AkiYangDev/sglang/blob/485b64401526053d46e0fcb7d9f22091407df880/device.txt). The graph column is a scope flag. See [#63242](https://github.com/sgl-project/sglang/pull/63242#accuracy-tests) for actual routing graph replays.

### GPQA Diamond with CANN experts held fixed

**Four-PR checkout before the argument cleanup (tree `90c5d2d4`).** The first two rows isolate the router.

| Expert provider | MegaGate | Correct | Valid choices | HTTP errors / truncations |
| --- | --- | ---: | ---: | ---: |
| CANN | Off | **183/198 (92.42%)** | 198 | 0 / 0 |
| CANN | On | **182/198 (91.92%)** | 198 | 0 / 0 |
| DeepGEMM | On | **182/198 (91.92%)** | 198 | 0 / 0 |

With CANN experts fixed, enabling MegaGate changed the score by **-1/198 (-0.51 percentage points)**. Both runs got 181 questions right and 14 wrong. 2 changed from correct to incorrect and 1 changed from incorrect to correct. The paired two-sided exact McNemar p-value is 1. Each question was sampled once. This comparison cannot establish equivalence or a systematic regression.

All three runs completed 198 HTTP requests successfully with 52,344 prompt tokens per run. The cache policy was the same. Prefill logs recorded zero cached tokens in every run. All 594 responses had valid choices. The third row also changes expert execution and shared FFN handling.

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

With CANN experts fixed, enabling MegaGate changed the score by **−1/198 (−0.51 percentage points)**. Both runs got 181 questions right and 8 wrong. Five changed from right to wrong, including one unparseable answer, and four changed from wrong to right. The paired two-sided exact McNemar p-value is 1.0. This single stochastic pair does not establish equivalence or a systematic regression.

Both CANN runs used the same cache policy. Prefill logs summed to 0 cached tokens with MegaGate off and 128 with it on. Each run saw 52,344 prompt tokens. Invalid choices retained the evaluator’s original incorrect grade. The DeepGEMM row also changes expert execution and shared FFN handling.

All three runs used the earlier four-PR revisions (#61681 `967e2522`, #63242 `b9d5821e`, #63113 `80f864dc`, #63114 `eaec1081`) (`python/sglang` tree `dadc3af5`). DeepSeek V4.1 Flash-1214 ran on eight NPUs with TP8, EP8, attention DP8, eager prefill and full decode graphs. Each run used sgl-eval 0.1.3, 198 GPQA Diamond questions, one sample per question, 128 threads, thinking at maximum reasoning effort, temperature 1, top-p 1 and a 125,000-token limit. The server seed was 61681 with no per-request seed. `DG_MEGA_GATE_CANN_COMPAT` was unset. The `e6f54c1` wheel predates that option.

**Terminal replays for `dadc3af5`.** These screenshots show the original evaluator logs and audit excerpts opened after each run. [Paired outcomes for all 198 questions](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/paired.csv) · [Verify the counts](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/verify.py)

**CANN, MegaGate off · 186/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/audit.txt)

![dadc3af5 GPQA Diamond, CANN, MegaGate off, 186 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann0/terminal.png)

**CANN, MegaGate on · 185/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/audit.txt)

![dadc3af5 GPQA Diamond, CANN, MegaGate on, 185 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/cann1/terminal.png)

**DeepGEMM, MegaGate on · 182/198** · [Evaluator log](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/eval.log) · [Metrics](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/metrics.json) · [Audit excerpt](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/audit.txt)

![dadc3af5 GPQA Diamond, DeepGEMM, MegaGate on, 182 of 198 correct](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/dadc3af5/full4/terminal.png)

</details>

In the [paired run at `a9a95961`](https://github.com/sgl-project/sglang/pull/61681#issuecomment-8219256878), regular routing scored **184/198** and MegaGate scored **183/198**. Both runs used CANN experts and the `e6f54c1` wheel, which predates the compatibility option. There were no request errors or truncations. Four answers changed from correct to incorrect and three changed in the other direction. Each run sampled once per question at temperature 1.

### Greedy generation on eight NPUs

The [paired runs at `88094dcc0`](#speed-tests-and-profiling) used the same CANN expert backend and identical input tokens. **The two routers produced different greedy outputs.** For the 128-token workload, only 20 of 192 requests matched at every position.

| Input / output tokens | Same first token | Same full sequence |
| --- | ---: | ---: |
| 256 / 1 | 167 / 192 | 167 / 192 |
| 2,048 / 1 | 175 / 192 | 175 / 192 |
| 256 / 128 | 168 / 192 | 20 / 192 |

[Generation comparisons](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/matches.csv) measure exact agreement. They do not measure task accuracy.

The regular router rounds logits to BF16. [MegaGate](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/deep_gemm/include/deep_gemm/simd/mega_gate.hpp#L11-L48) scores FP32 accumulators, which can change the last selected expert when scores are close. In a separate [rank 0 probe](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/route_probe.py) on the combined stack, both routers saw identical hidden states. Their expert sets agreed on [5,028 of 5,120 token-layer pairs](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/same-input-routes.csv). MegaGate agreed with the FP32 reference on all 5,120.

### Compatibility profile

Build [DeepGEMM 48ad4df](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/48ad4df5f054ba77e49abcdb6da3c7bf25090ec6) separately. Set `DG_MEGA_GATE_CANN_COMPAT=1` and `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1` before launch. The [provider selector](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/48ad4df5f054ba77e49abcdb6da3c7bf25090ec6/csrc/jit_kernels/heuristic_mega_gate.hpp#L9-L24) targets the 28-core CANN 9.3.0.P250 Flash profile with 384 experts, hidden size 5,120 and **1 to 8,192 physical rows per gate call**. It aligns the K reduction, BF16 rounding, scoring and normalization only within that profile. The previous profile ended at 2,048 rows. On this device, CANN used one K partition throughout the added range. With fixed synthetic inputs at 2,049 and 8,192 rows, the extended profile matched CANN exactly for all Top-6 IDs and weights. These are operator checks. SGLang falls back to ordinary routing at 8,193 rows with the default limit. This profile only affects routing, so the Combine scaling policy stays unchanged. The `e6f54c1` wheel used for the throughput comparison does not include this profile. The provider’s `tests/check_mega_gate_cann.py` checks through 2,048 rows. Set `limit = 8192` in `print_split_plan` to inspect the extended range.

<details>
<summary>Separate compatibility run with both fusions</summary>

**Flash-1214 with both fusions.** On eight 28-core NPUs with CANN 9.3.0.P250 and PyTorch 2.13, we compared main `6470c455c` with the same checkout plus `382f67972`. With TP8, EP8, attention DP8, eager prefill and full decode graphs, all 32 greedy token IDs matched for **40/40** requests in the original repeated workload and **64/64** additional requests (eight per length at 13, 63, 128, 255, 256, 257, 512 and 1,024 tokens). Eight logprob requests also matched at all 256 positions, including the top five IDs and logprobs.

</details>

### MQSMLA graph regression

- With two empty queries and a BF16 output prefilled with NaNs, an all-zero schedule left **32,768 NaNs per row**. The generated schedule wrote zeros to both rows. On one NPU, **90/90 graph replays** matched the pre-zeroed eager reference across full, partially padded and empty inputs, with and without compressed KV.
- The [buffer reuse test](https://github.com/sgl-project/sglang/blob/af7c565c44055c6a06e6f38e2a36014433895505/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L1397-L1436) checks the window, C1 and C2 tables at allocation and after reinitialization. All 138 tests in that file passed on CPU at `af7c565c4` (parent `1c483eb6e`).
- The full-model [attention-only comparison](#attention-output-initialization) matched every generated token across 78 variable-batch requests and 384 timed requests (**50,400 tokens**). Both runs used MegaGate. This checks the schedule change independently of the regular-router comparison above.

### Full-model breakable prefill

**Earlier model check.** We compared graph replay with an independent eager server using the same router. This test covers the full model, beyond the MQSMLA operator check above.

Flash-1214, language model only, eight NPUs, TP8/EP8/attention DP8, CANN fused experts, shared fusion off, no prefix caching or speculative decoding. Each batch had eight independent prompts, one per rank. We compared the last live token’s 129,280 next-token logits per prompt against a separate eager-prefill server with the same router. The requests alternated 128, 97, 128, 71, 128 and 127 tokens per rank. Input hashes matched after accounting for zero padding. All logits were finite.

| Router | Live rows per rank | Exact logit vectors | Same greedy token | Max absolute logit difference |
| --- | --- | ---: | ---: | ---: |
| MegaGate | 128 | 24/24 | 24/24 | 0 |
| MegaGate | 97, 71, 127 | 0/24 | 21/24 | 3.84375 |
| Regular | 128 | 24/24 | 24/24 | 0 |
| Regular | 97, 71, 127 | 0/24 | 20/24 | 7.46875 |

**Padded replay differs from ordinary eager prefill with both routers.** The full-bucket results do not establish padded equivalence. The MegaGate run used the working patch before the final hash-routing branch cleanup. The regular-router run included that cleanup. Neither probe changed the routing kernels. An earlier attempt to bypass graph dispatch inside the graph-enabled server hit an MQSMLA device error on the second forced eager batch. The table uses independent eager servers.

**Shape-matched control with MegaGate.** In a third server with prefill graphs disabled, we appended zeros to reach 128 tokens and selected the hidden state at the original last live position before the LM head. All **48/48** logit vectors matched replay exactly, including all 24 shorter prompts. This changes the model-visible length and the shape of the computation. It does not replace the ordinary eager comparison or identify the first layer where outputs diverge.

<details>
<summary>Replay evidence from the MegaGate server</summary>

The temporary probe printed `REPLAY_OK` after the breakable backend returned. The input IDs were already padded when the runner received them. These rank 0 excerpts show the same shape key and the live request lengths.

```text
REPLAY_OK 0 128 128 ShapeKey(size=128, variant_label=None, attention_variant=None, logits_variant=None)
VLCHK g0 0 True e1d08d745e1ce0545cd0 (1, 129280)
Prefill batch, #new-seq: 1, #new-token: 128, #cached-token: 0, full token usage: 0.00, window_128 token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: True
REPLAY_OK 0 128 128 ShapeKey(size=128, variant_label=None, attention_variant=None, logits_variant=None)
VLCHK g1 0 True fae7aae0d96030ab6469 (1, 129280)
Prefill batch, #new-seq: 1, #new-token: 97, #cached-token: 0, full token usage: 0.00, window_128 token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: True
REPLAY_OK 0 128 128 ShapeKey(size=128, variant_label=None, attention_variant=None, logits_variant=None)
VLCHK g2 0 True 315ea747573297813849 (1, 129280)
Prefill batch, #new-seq: 1, #new-token: 128, #cached-token: 0, full token usage: 0.00, window_128 token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: True
REPLAY_OK 0 128 128 ShapeKey(size=128, variant_label=None, attention_variant=None, logits_variant=None)
VLCHK g3 0 True f2176e25132026ce4aee (1, 129280)
Prefill batch, #new-seq: 1, #new-token: 71, #cached-token: 0, full token usage: 0.00, window_128 token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: True
REPLAY_OK 0 128 128 ShapeKey(size=128, variant_label=None, attention_variant=None, logits_variant=None)
VLCHK g4 0 True e9df008aafa0064d8ef5 (1, 129280)
Prefill batch, #new-seq: 1, #new-token: 128, #cached-token: 0, full token usage: 0.00, window_128 token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: True
REPLAY_OK 0 128 128 ShapeKey(size=128, variant_label=None, attention_variant=None, logits_variant=None)
VLCHK g5 0 True df69279246d2eeba92be (1, 129280)
Prefill batch, #new-seq: 1, #new-token: 127, #cached-token: 0, full token usage: 0.00, window_128 token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: True
```
</details>

</details>

## Speed Tests and Profiling

### End-to-end throughput with CANN experts

[Main `efb13ec7f`](https://github.com/sgl-project/sglang/commit/efb13ec7f0c2924fad16d4f16720665fafa0ddf1) (`base1`) vs. [the same checkout plus `88094dcc0`](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/prepare.sh) (`gate1`). Both used CANN `fused_op` in prefill and decode with shared-expert fusion disabled. This comparison predates the latest padding changes. Neither run included #63113 or #63114.

| Input / output tokens | Throughput | Regular | MegaGate | Change | Mean E2E per request, ms (regular → MegaGate) |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 / 1 | Input tok/s | 5,278.51 | 5,955.82 | +12.83% | 629.082 → 568.595 |
| 2,048 / 1 | Input tok/s | 6,246.43 | 6,900.81 | +10.48% | 3,974.618 → 3,593.284 |
| 256 / 128 | Output tok/s | 767.68 | 761.51 | −0.80% | 2,660.158 → 2,676.532 |

We started each server once. After warmup, we timed 12 batches per shape, each with 16 prompts in one `/generate` request. Rates are whole-node token counts divided by total timed batch duration. The [non-streaming client](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/client.py) measured batch wall time. E2E uses the per-request `e2e_ms` metric from the [results table](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/requests.csv). All paired input hashes matched, with no failures, cache hits or retractions. Changes in expert selection can also affect the time spent executing experts.

<details>
<summary>Hardware, launch settings, client logs and reproduction</summary>

- DeepSeek V4.1 Flash-1214 on eight NPUs (28 AI cores each), CANN 9.3.0.P250, PyTorch 2.13.0 and DeepGEMM `e6f54c1`.
- TP8, EP8, attention DP8, eager prefill with 1,024-token chunks and full decode graphs. Seeded random token IDs, temperature 0 and fixed output lengths.
- Use the [source preparation script](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/prepare.sh) and its companion files from the [benchmark archive](https://github.com/AkiYangDev/sglang/tree/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd) in a fresh directory. Run `bash prepare.sh` once. Set `MODEL_PATH` and a temporary `SGLANG_ADMIN_API_KEY` in the benchmark environment. Start [the server](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/launch.sh) with `bash launch.sh base1`. Once ready, run the following in a second terminal in the same directory.

```bash
mkdir base1
python3 client.py base1
python3 profile_decode.py base1 profile
```

Stop the server, then repeat with `gate1` in both terminals. [Profiling](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/profile_decode.py) runs separately from timing.

[Batch times and input hashes](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/batches.csv) · [Aggregate rates](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/requests.csv) · [Regular client log](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-client.log) · [MegaGate client log](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-client.log)

</details>

### MindStudio Insight

Each rank replaced one `MatMulV3` and one `MoeGatingTopK` per layer with one `MegaGate`. The CANN `MegaMoe` count stayed the same. The [mean interval](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/operators.csv) from the end of `RmsNorm` to the start of `MhcPost` on the same stream **fell 22.15% in prefill and rose 1.83% in decode**. This interval includes expert execution.

| Stage | Steps × local rows | MatMulV3 + MoeGatingTopK → MegaGate per rank | CANN MegaMoe per rank | Mean interval across 8 ranks, µs |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 4 × 128 | 160 + 160 → 160 | 160 | 4,444.92 → 3,460.43 |
| Decode | 10 × 2 | 400 + 400 → 400 | 400 | 180.75 → 184.06 |

The highlighted slice in each **rank 0** screenshot is the CANN `MegaMoe` call shared by both runs. Compare the routing calls immediately before it. The table uses [all-rank operator counts](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe-operations.csv) and [1,280 prefill and 3,200 decode intervals per variant](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/intervals.csv).

**Prefill on rank 0, step 2, invocation 20.** Look immediately before the selected CANN MegaMoE kernel.

**Regular router with CANN experts** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-rank0.zip)

[![Regular router with CANN experts in prefill](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-prefill.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-prefill.png)

**MegaGate with the same CANN experts** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-rank0.zip)

[![MegaGate with the same CANN experts in prefill](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-prefill.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-prefill.png)

**Decode on rank 0, step 5, invocation 20.** The fused gate removed a launch. The surrounding interval grew by 3.31 µs on average.

**Regular routing before CANN MegaMoE** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-rank0.zip)

[![Regular routing before CANN MegaMoE in decode](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-decode.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-decode.png)

**Fused routing before CANN MegaMoE** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-rank0.zip)

[![Fused routing before CANN MegaMoE in decode](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-decode.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-decode.png)

Download the rank 0 traces for [regular routing](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-rank0.zip) and [MegaGate](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/gate1-rank0.zip). Extract each archive and open `trace_view.json` under the `prefill` or `decode` directory in MindStudio Insight. [Timing extraction](https://github.com/AkiYangDev/sglang/blob/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/collect.py) · [Measurements with both fusions](https://github.com/sgl-project/sglang/pull/63114#speed-tests-and-profiling)

### Attention output initialization

We compared `070cf29ce` with the same checkout plus only the attention change from [af7c565c4](https://github.com/sgl-project/sglang/commit/af7c565c44055c6a06e6f38e2a36014433895505). Both runs used Flash-1214, eight 28-core NPUs, CANN 9.3.0.P250, sgl-kernel-npu 2026.11.0.post4, DeepGEMM `e6f54c1`, TP8, EP8, attention DP8, eager prefill and full decode graphs. Each server started once. We timed 24 matched batches of 16 prompts at 256 input and 128 output tokens, temperature 0, with no cache hits, failures or retractions. Profiling ran separately.

| Metric | Per-layer output fill | Seeded schedule |
| --- | ---: | ---: |
| BF16 output fills per rank over 10 decode steps | 400 | 0 |
| Cumulative fill time per step, mean across ranks | 145.09 µs | 0 µs |
| MQSMLA / MegaGate calls per rank over 10 steps | 400 / 400 | 400 / 400 |
| Whole-node output throughput (tokens/s) | 768.02 | 771.69 |

The fill disappeared on every rank. The throughput difference was +0.48% (paired batch bootstrap 95% interval −0.90% to +1.87%). This run does not establish a repeatable end-to-end speedup.

## Checklist

- [x] Ran pre-commit on the changed files and checked the diff for whitespace errors.
- [x] Tested standalone routing, valid-row masks, KV admission and the combined fallback boundary.
- [x] Documented activation, fallback, numeric differences and the limits of the compatibility profile.
- [x] Documented the test setup and identified the revisions used for performance and accuracy measurements.
