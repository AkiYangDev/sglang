# Implementation notes for [SGLang #63114](https://github.com/sgl-project/sglang/pull/63114) at 84d96591

[Compare `cd81b20c` → `84d96591`](https://github.com/sgl-project/sglang/compare/cd81b20cddcdb15094ed4f0d1041f82637a295eb...84d96591916081b1722c7eebfcebe3a50ee19546) · 11 files · +652 / −71

| File | Change and reason |
| --- | --- |
| [`arg_groups/fields/exec_.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/arg_groups/fields/exec_.py#L1169-L1179) | Show the default CANN and fixed Decode configurations. |
| [`arg_groups/moe_hook.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/arg_groups/moe_hook.py#L496-L537) | Validate the worker configuration and log the resolved provider and phases. |
| [`layers/moe/utils.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/layers/moe/utils.py#L160-L253) | Keep both warmup paths on the same packed weights, even on a fixed PD worker. |
| [`npu/quantization/fp4_moe_methods.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/quantization/fp4_moe_methods.py#L145-L194) | Select the scaling stage before Top-K construction. Pack MXFP4 from checkpoint order and skip the CANN conversion only for DeepGEMM. |
| [`models/deepseek_v2.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/models/deepseek_v2.py#L1909-L1928) | Skip the standalone shared FFN when Combine includes it. [Return the complete result](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/models/deepseek_v2.py#L2096-L2108) without scaling or adding it again. |
| [`layers/moe/token_dispatcher/ascend_ops.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L217-L291) | Configure Combine per layer. Size DeepGEMM from scheduler limits independently of MC2 and check both local and peer row counts. |
| [`npu/moe/deepgemm.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/deepgemm.py#L175-L234) | Configure the per-layer weights, launch grid and scaling policy. On 28-core EP8, select the full grid to avoid stale rows after prefill. |
| [`npu/moe/mega_moe.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L227-L266) | Register the main workspace before KV sizing. Compatible DSPARK drafts can reuse its storage. |
| [`platforms/npu.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/platforms/npu.py#L107-L125) | Pack shared weights after both MXFP8 projections finish loading. |
| [`npu/moe/test_a5_megamoe_workspace.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/test/registered/unit/npu/moe/test_a5_megamoe_workspace.py#L67-L101) | Check when draft and target layouts can share storage. |
| [`npu/moe/test_ascend_ops.py`](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/test/registered/unit/npu/moe/test_ascend_ops.py#L522-L571) | Check post-scaling and one launch per rank for 0, 4,096, 4,097 and 8,192 rows. |

The CANN path does not import DeepGEMM. Weight packing builds on [the Ascend performance branch](https://github.com/randgun/sglang/tree/dsv41-perf-1202).

### How the adapter handles each layer

| Step | Implementation |
| --- | --- |
| [Validate the deployment](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/deepgemm.py#L77-L126) | Check the MXFP4 checkpoint loader, arch35, TP/EP rank order, attention DP, fixed placement and SwiGLU. Reject overlapping batches, deterministic mode, memory saver and weight caching. |
| [Pack weights](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/deepgemm.py#L235-L275) | Pack checkpoint-order MXFP4 routed weights and one or two replicated MXFP8 shared experts. Pair the E8M0 scale bytes without numeric conversion. [DeepGEMM applies the FP4 correction](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/mega/inference.py#L120-L130) once. |
| [Configure Combine](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/deepgemm.py#L215-L233) | Scale the routed sum before adding the shared result unless Top-K already applied the factor. Use general Combine for models with hash layers because routes can repeat. |
| [Borrow registered slots](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/deepgemm.py#L280-L290) | Check capacity and look up the matching workspace geometry directly in `route_slots` before returning views. Borrowing cannot start collective allocation. |
| [Execute the collective](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/deepgemm.py#L292-L327) | Quantize BF16 activations for every nonempty rank. Avoid copying routes already in the buffer. An idle rank skips staging and still joins the collective. |

### What happens at 4,097 rows?

With an 8,192-row workspace, a rank submits all 4,097 rows in one call. Empty peers join with zero rows. Capacity above 4,096 or hash routing selects general Combine. The scheduler can still chunk prompts.

### Package and deployment

**Example build e6f54c1 of DeepGEMM-Ascend for Linux aarch64, CPython 3.12, PyTorch 2.13.0** · [ARM64 wheel](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79/wheels/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl) · [Installation](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79/wheels#readme)

| Area | Requirement |
| --- | --- |
| Expert layout | DeepSeek V4 MXFP4 checkpoint loader and one or two replicated MXFP8 shared experts. Online W4A8 uses the same GMM kernels but skips DeepGEMM packing. End-to-end runs used one shared expert. |
| Parallelism | `EP >= 2`, evenly partitioned routed experts, matching TP and EP ranks, and one attention DP shard per EP rank. |
| Prefill | Workers that can run prefill need a positive `--chunked-prefill-size`. With chunking disabled, the first prompt can exceed `--max-prefill-tokens`. A dedicated decode worker can disable chunking. |
| Execution | Mixed and role-switching workers require `fused_op` for both phases. Disable SBO and TBO to serialize workspace use. |
| Weight lifetime | Keep `--weight-cache-mode off` and memory saver disabled. The IPC loader expects checkpoint shapes and dtypes, while DeepGEMM packs the experts during loading. Online weight updates remain unsupported. |
| Placement | Use fixed expert placement. Online EPLB and deterministic execution are unsupported. |

<details>
<summary>Wheel checksum and source revision</summary>

The ARM64 wheel above has SHA-256 `91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88`. It omits the batched SYRK binding because CANN 9.2 lacks `aclnnGemmSyrk`.

The reference build uses [DeepGEMM-Ascend at e6f54c1](https://github.com/AkiYangDev/DeepGEMM-Ascend/tree/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3).

</details>

**Workspace sizing.** Fixed prefill workers use the per-rank prefill ceiling. Fixed decode workers reserve the per-rank request limit times the maximum verification width (one for ordinary decode). Mixed and role-switching workers use the larger of those two bounds. For example, `--max-running-requests 1024` with attention DP8 and five rows per request needs `(1024 // 8) × 5 = 640` rows per rank even with a 512-row prefill chunk.

DeepSeek V4 defaults to 256 requests across the attention DP group, giving 32 rows per rank for plain decode on DP8. Only an unresolved request limit uses the scheduler's automatic cap of 4,096 requests **per worker**. DeepGEMM ignores `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK`. CANN keeps its existing checks.

### Choosing a DeepGEMM build

For **28-core EP8**, use a build with configurable MegaMoE launches. Before packing weights, the adapter rejects fixed 32-core builds on a 28-core device. On 28-core EP8 the adapter passes `num_ai_cores=28`. Other grids retain the library default. The routing scale policy is independent of this check.

| DeepGEMM-Ascend revision | Launch behavior | Evidence |
| --- | --- | --- |
| [DeepSeek `fd5d22d`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/apis/mega_moe.hpp#L174-L178) and [baimangmang3 `5b92e13`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/csrc/apis/mega_moe.hpp#L215-L219) | Require 32 AI cores at launch. | Source check |
| [AkiYangDev `e6f54c1`](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/deep_gemm/mega/inference.py#L253-L268) | Supports 28-core EP8 with MTE. | 28-core compatibility and 32-core EP8 tests |
| [AkiYangDev `b37634a`](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/b37634a2fee9567dc848fe8677db053468304c21/csrc/jit_kernels/mega_moe.hpp#L38-L58) | Selects the schedule based on the device and communication mode. | Five-PR GPQA on 28-core EP8 and earlier 32-core barrier comparison |

### Routed scaling at the Top-32 boundary

DeepGEMM accepts up to [32 routed experts](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/apis/mega_moe.hpp#L37). Its [post-scale path](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/apis/mega_moe.hpp#L207-L211) needs another mask bit for the shared FFN. The loader asks the adapter to choose the scaling order when it creates the MoE runner. The default CANN path does not import DeepGEMM.

| Provider and routed Top-K | Where the model factor is applied |
| --- | --- |
| Post-scale API available, Top-1 through Top-31 | Combine rounds the routed sum to BF16, scales it, then adds the shared FFN. |
| Top-32 or an older API | Top-K scales the routed weights. Combine receives no post-scale argument, even when the factor is 1.0. |

For ungrouped softmax without correction bias, apply #63445 before relying on a non-unit scale at Top-K. The fast softmax operator otherwise omits the factor. The `sqrtsoftplus` router handles its own scaling.

Direct writes preserve the scaling policy. The order matters because the two paths round at different points. On Flash-1017 we replayed the same 13-row input, expert IDs and weights from each of 40 MoE layers. Scaling in Top-K changed 2,527,923 of 2,662,400 BF16 output elements. Moving the model factor of `1.5` into Combine matched every element. Passing `1.0` after multiplying the weights in Top-K still changed 825,154 elements.

### DSPARK workspace reuse

[Draft registration](https://github.com/sgl-project/sglang/blob/84d96591916081b1722c7eebfcebe3a50ee19546/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L88-L143) can reuse an existing target allocation because DSPARK runs draft and verify sequentially. Each retains its own input views. The EP group and Combine policy must match. In general mode the projection widths and shared expert count must agree, and draft expert count, Top-K and token capacity cannot exceed the target values. Automatic mode requires identical layouts because [kernel selection can depend on routing dimensions](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/jit_kernels/mega_moe.hpp#L28-L41). Otherwise the draft allocates separately. CANN allocation is unchanged.
