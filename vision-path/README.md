# DeepSeek V4.1 image latency on Ascend 910C

## What changed

[SGLang d6cfffa6ef](https://github.com/sgl-project/sglang/commit/d6cfffa6ef84c5ac02ac79928c59b7f7c7e74654) moves pixel normalization before patch packing on Ascend 910C. [The previous revision](https://github.com/sgl-project/sglang/commit/d27371ca1706b9a5d0e5aebe8e8398680b22b423) transposed the RGB bytes first. Each pixel still uses the same FP32 arithmetic and one BF16 rounding. Both revisions use [sgl-kernel-npu fed157c291](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90). No new flag or operator is needed.

## Bytes to synchronized visual embeddings

The 10 rows below measure a single outstanding request on one Ascend 910C logical device. They exclude language prefill and decoding. Each arm ran separately on the same device with the same CANN 9.3.0.P253 B200 installation, 266 checkpoint tensors and input bytes. TP was one. Graph replay and cross-request embedding reuse were disabled. Both processes used two PyTorch CPU threads. The vLLM harness allowed up to four parallel image decodes. SGLang enabled NPU preprocessing and vision fusion with the auto processor.

| Case | SGLang P50 | vLLM P50 | Candidate P50 | P50 reduction vs vLLM (%) | SGLang P95 | vLLM P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 20.11 | 37.38 | 34.59 | 46.21 | 20.55 | 39.24 |
| dog | 20.08 | 37.88 | 34.74 | 47.00 | 21.29 | 38.44 |
| png | 21.58 | 42.15 | 39.07 | 48.82 | 21.63 | 42.61 |
| odd | 20.08 | 37.98 | 35.02 | 47.12 | 20.13 | 38.49 |
| pair | 38.54 | 54.73 | 54.21 | 29.59 | 40.62 | 55.36 |
| triple | 54.81 | 80.26 | 81.84 | 31.71 | 92.61 | 82.09 |
| large | 199.46 | 275.28 | 271.13 | 27.54 | 199.98 | 284.41 |
| largepng | 223.21 | 338.90 | 337.11 | 34.14 | 226.97 | 350.62 |
| bigpair | 296.44 | 399.45 | 390.99 | 25.79 | 301.14 | 402.98 |
| mixed | 391.17 | 509.04 | 504.19 | 23.16 | 399.42 | 513.17 |

Run `python verify.py` to recompute the percentiles and check the exported windows. Times are in milliseconds. Each main arm has two independent launches with eight warmups per input followed by 20 measured requests each. We pooled 40 samples, taking the median and nearest-rank P95. Run order was sg38, vl38, cand38, opt38, vl38rep, opt38rep. The repeat ran vLLM first and SGLang second. The candidate has a single set of 20 and is exploratory. All 40 samples are retained, including a cluster of slow encode calls on the first SGLang triple run. Triple P95 was higher on SGLang. The separate profiling pass cannot identify the cause of those outliers.

Single and dog are landscape and portrait JPEGs. PNG uses the landscape image. Odd uses an adjacent image size. Pair is landscape plus portrait. Triple repeats the first image after the pair. Large and largepng use a 2400 × 1700 image. Bigpair adds a square image to the large JPEG. Mixed uses the large JPEG, portrait and wide image in that order.

### Source and runtime

* opt38 and opt38rep load the PR vision modules on the SGLang runtime with PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. sg38 is the previous revision. SGLang runs process_mm_data_async and get_image_feature.
* vl38 and vl38rep use [vLLM Ascend vision](https://github.com/vllm-project/vllm-ascend/tree/0eca7cf5b1d2cc481f2e6b15de6e48c2f565ee3d/vllm_ascend/models/deepseek_v41) and [vLLM multimodal processing](https://github.com/vllm-project/vllm/tree/89353a379f439ce2ea8daa0c12ed00c741290b37/vllm/models/deepseek_v41/common). The harness calls ImageMediaIO, DeepseekV4VLProcessor and the model's _process_image_input with the native BF16 ViT and aligner. The source overlay covers vl_model, vision, mm_preprocess, vl_cudagraph and both shared V4 vision files. The installed runtimes were vLLM 0.34.0+empty, vLLM Ascend 0.34.0rc2.dev142+g4d4b56587, PyTorch 2.13.0 and torch_npu 2.13.0.post1. Neither stack is a full rebuild from the latest main branch.
* cand38 replaces the Ascend vision file with [PR 25835 at a7262d4](https://github.com/vllm-project/vllm-ascend/pull/25835). Single-image differences between vLLM runs include run-to-run variation. That patch changes multi-image merging.

### Unprofiled stage medians

| Case | SGLang host | vLLM host | SGLang encode + sync | vLLM encode + sync |
| --- | ---: | ---: | ---: | ---: |
| single | 1.49 | 8.71 | 18.62 | 28.68 |
| dog | 1.48 | 8.71 | 18.55 | 29.14 |
| png | 3.06 | 12.91 | 18.52 | 29.19 |
| odd | 1.48 | 8.83 | 18.59 | 29.13 |
| pair | 2.28 | 16.40 | 36.19 | 38.39 |
| triple | 2.71 | 24.96 | 52.08 | 55.14 |
| large | 11.65 | 74.21 | 187.75 | 200.91 |
| largepng | 33.72 | 136.09 | 189.49 | 202.81 |
| bigpair | 12.15 | 88.08 | 284.26 | 310.98 |
| mixed | 12.86 | 100.44 | 378.12 | 408.92 |

Preparation ends at the processor return. The second interval includes upload, remaining preprocessing, model execution and synchronization. These boundaries assign more work to the device in SGLang. Medians of two stages need not sum to the overall median. [Individual timings](samples.csv) and [input and output checks](outputs.csv) include every run. Output spans and shapes agree across frameworks. Both SGLang runs reproduce sg38 embeddings bit for bit. vLLM embeddings differ numerically. FP64 cosine on vl38rep was at least 0.99925. This does not establish answer accuracy.

## MindStudio Insight timeline

The profiler recorded separate CPU and NPU activities with Level 1 and database and text export. Each process ran one warmup step and one active step. The active step contains three requests per input. For each DB, Insight Timeline found 12 named PyTorch slices. Each matched the start and duration in PYTORCH_API exactly. Device tasks are assigned using CANN_API launch times and TASK.connectionId to avoid mixing host and device clock boundaries. All compute tasks are accounted for across the 12 windows. Active time counts the union of compute task intervals. FIA is the sum of FusedInferAttentionScore durations. Pre-MM sums compute tasks before the first matrix multiplication. Its scope depends on where each framework resizes the image.

| Input | Run | Profiled wall (ms) | Active (ms) | FIA (ms) | Pre-MM (ms) | Tasks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| single | sg38 | 23.71 | 17.95 | 6.51 | 0.36 | 386.00 |
| single | opt38 | 23.62 | 17.87 | 6.37 | 0.33 | 386.00 |
| single | vl38 | 42.59 | 20.40 | 6.60 | 0.00 | 706.00 |
| pair | sg38 | 39.34 | 34.59 | 12.02 | 0.75 | 734.00 |
| pair | opt38 | 39.38 | 34.41 | 11.87 | 0.69 | 734.00 |
| pair | vl38 | 56.29 | 33.94 | 12.13 | 0.00 | 728.00 |
| large | sg38 | 203.14 | 190.84 | 142.77 | 1.68 | 388.00 |
| large | opt38 | 200.75 | 188.58 | 140.43 | 1.48 | 388.00 |
| large | vl38 | 272.08 | 197.82 | 143.05 | 0.00 | 706.00 |
| mixed | sg38 | 398.79 | 378.77 | 275.89 | 1.69 | 1152.00 |
| mixed | opt38 | 392.13 | 373.76 | 271.21 | 1.48 | 1152.00 |
| mixed | vl38 | 507.37 | 399.34 | 272.43 | 0.00 | 750.00 |

[All 36 windows](insight-windows.csv) include the exact marker names. Use the unprofiled timings above for latency comparisons. On the pair, vLLM has slightly less device active time. On the large JPEG, attention accounts for most of both traces. The difference in host work explains most of the overall advantage.

### Isolating patch packing

For an HWC byte tensor, the microbenchmark included normalization and packing into CHW patches of size 14. The median of seven synchronized batches, each replaying ten graphs of eight calls, is reported per call. This microbenchmark uses graph replay only to isolate device work. All four outputs matched exactly.

| Grid | Pack bytes first (µs) | Normalize first (µs) |
| --- | ---: | ---: |
| 34 × 46 | 116.9 | 82.1 |
| 78 × 110 | 440.5 | 239.0 |
| 32 × 32 | 87.1 | 68.2 |
| 64 × 64 | 230.7 | 138.3 |

In the large JPEG trace, compute before the first matrix multiplication fell from 1.681 to 1.484 ms. Attention timing also moved between runs. Only the small pre-projection change is consistent with the isolated optimization.
