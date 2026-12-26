# Packed image projections on Ascend 910C

[Previous SGLang revision d6cfffa6ef](https://github.com/sgl-project/sglang/commit/d6cfffa6ef84c5ac02ac79928c59b7f7c7e74654) and [current revision 992f00b7bf](https://github.com/sgl-project/sglang/commit/992f00b7bfe8412c8c63c29e294099f104efcf60) use the same [vision operators](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90). The change is local to the SGLang NPU backend.

## How the projections work

Concatenating images before a single large BF16 matmul changed 1,039 QKV values on a three-image probe with 1,564 rows per image. Each projection therefore retains its original per-image input shape. The previous path materialized one result per image and concatenated them. The new path passes disjoint row slices of a shared output to mm or addmm. Only the pointwise SiLU and multiply span all rows of the packed MLP.

The output bytes matched on all [ten inputs](outputs.csv). The 910C device suite passed 18 tests with one 950-only skip. It compares unequal grids with independently encoded images. The CPU-visible SGLang path still uses an 8,192-patch packing budget. No capture limit, affinity setting or kernel interface changed.

## Paired timing

One Ascend 910C logical device, CANN 9.3.0.P253 B200, PyTorch 2.15.0, torch_npu 2.15.0.dev20261120. The harness loaded the same 266 vision tensors in BF16, used TP1, two PyTorch CPU threads, NPU preprocessing, fused blocks and one request at a time. It measured compressed image bytes through synchronized visual embeddings, with no embedding reuse. Timing excludes language prefill and decoding. The small pair is a landscape and portrait JPEG. The triple repeats the landscape after the pair. Each small image has 1,564 patches.

The paired ab39 run switched the block implementation inside the same process with graph replay disabled. Mixed traffic used six shuffled rounds in alternating arm order. Each round processed ten triples, three pairs, three small single images and a large JPEG per arm. Steady traffic used two blocks of 40 requests per case per arm in base/new/new/base order, with four warmups per block.

| Input | Samples per arm | Previous P50 | New P50 | Previous P95 | New P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed traffic, small triples | 60 | 56.44 | 54.70 | 58.68 | 58.06 |
| Mixed traffic, pairs | 18 | 40.42 | 38.58 | 44.08 | 39.53 |
| Repeated small triples | 80 | 55.02 | 53.46 | 55.29 | 55.68 |
| Repeated pairs | 80 | 38.90 | 37.75 | 40.29 | 41.53 |

All latencies are in ms. Repeated triples spent 35.27 → 29.71 ms submitting the encoder and 52.10 → 50.67 ms between NPU events. These intervals overlap. The observed peak PyTorch allocation for repeated triples was unchanged at 1,196,859,904 bytes. The median improved, while the steady P95 did not. A pair of slow requests in mixed traffic remained visible in the maximum.

## MindStudio Insight

The before and after captures use 32 small triples each, collected separately from the paired timings. We checked all 64 Timeline search results against PYTORCH_API. TASK.connectionId links device compute to CANN_API launches inside each host window. The direct39 trace records the initial implementation of the same direct writes. The final version also scopes the MLP temporary and preserves custom projection calls. See [all window measurements](windows.csv).

| Per triple | Previous | Direct writes |
| --- | ---: | ---: |
| Compute tasks | 984 | 824 |
| ConcatD calls | 104 | 8 |
| Packed SiLU calls | 96 | 32 |
| ConcatD time, ms | 1.364 | 0.104 |
| Active compute union, ms | 50.169 | 49.109 |
| Profiled host window, ms | 55.957 | 56.150 |

The profiler adds overhead. For the separate unprofiled bursts of 240 requests per arm, P50 moved from 54.896 to 53.962 ms and P95 from 55.360 to 56.446 ms.

## Investigating outliers

In ab39, mixed triples 17 and 18 on the new path took 102.10 and 95.31 ms. The main thread used 97.74 and 91.03 ms of CPU time with less than 0.5 ms spent in the final synchronization and no recorded Python GC. The host spent most of these requests submitting work. The NPU event interval includes gaps waiting for the host. The profiling windows above do not contain these two spikes.

* **Graph replay.** In grids39, 120 mixed-traffic triples per arm gave P50/P95 of 54.15/55.33 ms eager, 58.82/65.43 ms for per-image replay and 53.22/59.38 ms for experimental packed replay. Replaying the packed graph reduced median CPU time from 32.82 to 7.84 ms, but required raising the capture limit for this experiment and did not improve P95.
* **CPU placement.** A slow pair followed a CPU migration. In pin39, the same mixed sequence with 160 triples per arm gave P95 of 55.11 ms under the default mask and 53.91 ms after restricting workers to one hardware thread per core on one NUMA node. The first three bound triples took 91.10, 79.79 and 73.90 ms. The switch itself is a confounder.
* **Startup control.** In boot39, the same 36-core mask applied at container start gave P50/P95/P99/max of 53.26/53.95/55.25/55.41 ms over 240 mixed-traffic triples. This separate run does not establish CPU migration as the sole cause of the spikes.

[Raw samples](timing.csv) use ms for prep, enqueue, sync, total, npu and cpu. The counters are voluntary context switches, involuntary switches, minor faults, GC callbacks and whether the main thread ended on a different CPU. The last field is empty when unavailable. Run `python verify.py` to recompute the sample medians, nearest-rank percentiles and task counts. [Earlier vLLM Ascend comparison](https://github.com/AkiYangDev/sglang/tree/88a2bb06954f42c2bd558c32da06eb853e07a3fd/vision-path) used the previous SGLang revision.
