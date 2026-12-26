# DeepSeek V4.1 image latency on Ascend 910C

[Download the two MindStudio profiles, sixteen original timelines and all samples](MindStudio-910C.zip)

For a 574 × 424 JPEG, **SGLang took 20.04 ms and vLLM Ascend took 32.90 ms** at the median. Across ten inputs the reduction was 22.9–42.0%. This compares two configured vision paths on one device. The cleanup in this revision preserves the algorithms. These numbers do not measure the effect of renaming buffers or adding comments.

## Bytes to synchronized image embeddings

| Input | SGLang P50 | vLLM Ascend P50 | P50 reduction | SGLang P95 | vLLM Ascend P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 574 × 424 JPEG | 20.04 | 32.90 | 39.1% | 20.12 | 33.04 |
| 424 × 574 JPEG | 19.98 | 32.85 | 39.2% | 20.14 | 33.07 |
| 574 × 424 PNG | 21.57 | 37.22 | 42.0% | 21.66 | 37.44 |
| 573 × 424 JPEG | 20.09 | 33.04 | 39.2% | 20.16 | 33.43 |
| Two small JPEGs | 36.87 | 54.77 | 32.7% | 37.22 | 55.68 |
| Three small JPEGs | 53.24 | 78.37 | 32.1% | 54.24 | 80.83 |
| 2400 × 1700 JPEG | 200.32 | 267.81 | 25.2% | 203.86 | 272.87 |
| 2400 × 1700 PNG | 227.01 | 332.74 | 31.8% | 228.86 | 340.42 |
| Large + square | 296.81 | 397.01 | 25.2% | 299.46 | 401.32 |
| Large + portrait + wide | 389.36 | 504.90 | 22.9% | 396.06 | 510.83 |

All times are in ms. We measured from in-memory JPEG or PNG bytes through decode, resize, patch preparation, transfer, ViT, aligner, image delimiters and final device synchronization. There was one outstanding request, TP1, no graph replay and no cross-request embedding reuse. The benchmark excludes transfer over the network, the serving scheduler, language prefill and generation.

Both processes ran separately on the same Ascend 910C logical device with CANN 9.3.0.P253 B200, two PyTorch CPU threads, the same affinity and CPU quota, identical input bytes and 266 checkpoint tensors. Run order was vl50, sg50, sg50rep, vl50rep. Each launch did eight warmups followed by 20 measurements per input. The table pools both runs, using the median and nearest-rank P95 of 40 observations. P95 is sensitive to the small sample size. Profiling was a separate pass after the first timed run of each engine.

* [SGLang 995857af01](https://github.com/sgl-project/sglang/commit/995857af017a051ae91ee5fc9ebe90f5cf618cf0) used the auto processor with the Rust extension, device resize, [vision operators fed157c291](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90), BF16 vision fusion and graph capacity zero. The timed calls were `process_mm_data_async` and `get_image_feature`. PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120.
* [vLLM Ascend d07c071d2f](https://github.com/vllm-project/vllm-ascend/tree/d07c071d2fecd04d62667bf78008c6331f3a1dbf/vllm_ascend/models/deepseek_v41) supplied the vision tower and VL model. [vLLM 9d49a78b23](https://github.com/vllm-project/vllm/tree/9d49a78b231fb8d2a278f59806f1d506927d3a46/vllm/models/deepseek_v41/common) supplied the V4.1 processor and graph helper plus the V4 vision modules. We loaded these files on the installed vLLM 0.34.0 / vLLM Ascend 0.34.0rc2.dev142 runtime, including its `ImageMediaIO`, with up to four parallel image decodes. The harness called `DeepseekV4VLProcessor` and `_process_image_input`. PyTorch 2.13.0 and torch_npu 2.13.0.post1. [Source files and Git blob IDs](vision-sources.csv) identify the exact overlay. This was a vision source update on an existing runtime, so the results include software stack differences.

Pair uses landscape and portrait. Triple repeats landscape after the pair. The square image is 1050 × 1050 and the wide image is 1792 × 896. All multi-image inputs are JPEG. Image hashes, span lengths and output shapes matched across engines. Both launches reproduced their respective [earlier embedding hashes](https://github.com/AkiYangDev/sglang/blob/88a2bb06954f42c2bd558c32da06eb853e07a3fd/vision-path/outputs.csv) for all ten cases. The FP64 cosine values in outputs.csv come from those identical tensor pairs (sg38 and vl38rep). The minimum was 0.99925. Cross-engine outputs differ and this test does not assess answer accuracy.

## Where SGLang saves time

The vLLM processor resizes images with Pillow and prepares patches on the host. SGLang can send decoded RGB bytes to the NPU and resize there. Compare both stages together because work moves across their boundary. The figures below subtract SGLang from vLLM Ascend in ms. Arithmetic means over all 40 samples make the two stages additive before rounding. The first table reports percentiles separately.

| Input | Host preparation saved | Processor return to sync saved | Total saved | Host share |
| --- | ---: | ---: | ---: | ---: |
| 574 × 424 JPEG | 7.06 | 5.77 | 12.83 | 55.1% |
| 424 × 574 JPEG | 7.04 | 5.82 | 12.85 | 54.7% |
| 574 × 424 PNG | 9.69 | 5.94 | 15.63 | 62.0% |
| 573 × 424 JPEG | 7.15 | 5.94 | 13.08 | 54.6% |
| Two small JPEGs | 14.19 | 3.33 | 17.53 | 81.0% |
| Three small JPEGs | 21.73 | 3.36 | 25.09 | 86.6% |
| 2400 × 1700 JPEG | 57.16 | 10.65 | 67.81 | 84.3% |
| 2400 × 1700 PNG | 100.50 | 6.00 | 106.50 | 94.4% |
| Large + square | 74.22 | 24.59 | 98.81 | 75.1% |
| Large + portrait + wide | 84.89 | 30.89 | 115.79 | 73.3% |

**What changed in the 32 vision blocks?** The QKV projection and attention run separately on both engines. Between them, SGLang fuses the split and rotary embedding into one task per block. The vLLM Ascend trace shows nine tasks per block (three slices, a pack, two casts, two concatenations and rotary embedding). SGLang also combines two residual additions per block with the following RMS normalizations.

| Kernel group | SGLang tasks | vLLM Ascend tasks | 574 × 424 SGLang / vLLM (ms) | 2400 × 1700 SGLang / vLLM (ms) |
| --- | ---: | ---: | ---: | ---: |
| QKV split and RoPE | 32 | 288 | 1.13 / 2.74 | 5.33 / 11.86 |
| Residual add and RMSNorm | 64 | 128 | 1.10 / 1.87 | 3.57 / 5.82 |
| Attention (FIA) | 32 | 32 | 6.36 / 6.64 | 140.39 / 140.89 |
| Gated activation | 32 | 32 | 0.93 / 0.87 | 3.98 / 3.67 |

Each cell is the median of three per-request kernel sums from a separate profile. vLLM Ascend's SwiGLU was faster. Attention was close on large inputs. The two fused groups account for about 2.38 ms less kernel time on the small JPEG and 8.78 ms on the large one. These are nested in the second stage, so adding them to the wall-time savings would double count them.

### Block 16 on the single JPEG

These are matching device views within sg50_single_1 and vl50_single_1. The first pair centers on the same attention call. In the second pair, compare the tasks **between the QKV projection and attention**. The highlighted rotary kernel on vLLM Ascend only performs part of that work. In the last pair, compare the tasks between the output projection and the next MLP projection. Slice Detail gives the selected task only. Use kernel-groups.csv for complete groups. Run `python breakdown.py` after extraction to check the calculations and device screenshots.

**FIA · 1.26 ms**

SGLang

![SGLang · FIA · 1.26 ms](sg50-block.png)

vLLM Ascend

![vLLM Ascend · FIA · 1.26 ms](vl50-block.png)

**QKV + RoPE · 640 µs**

SGLang

![SGLang · QKV + RoPE · 640 µs](sg50-rope.png)

vLLM Ascend

![vLLM Ascend · QKV + RoPE · 640 µs](vl50-rope.png)

**Residual + RMSNorm · 220 µs**

SGLang

![SGLang · Residual + RMSNorm · 220 µs](sg50-norm.png)

vLLM Ascend

![vLLM Ascend · Residual + RMSNorm · 220 µs](vl50-norm.png)

## Reading the timeline

In MindStudio Insight 26.3.0, import each extracted `*_ascend_pt` directory separately. Search for the marker names below. Each screenshot shows the median-duration request of three profiled samples per case and engine. Read the white outline and **Wall Duration** in Slice Detail. Each pair uses the same scale. Nearby requests are visible outside the outline. The profiler adds overhead, particularly to small requests. Use the first table for performance claims.

| Marker | Wall | Host prepare | Vision through sync | Active compute | FIA sum | MatMul sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sg50_single_1 | 23.84 | 1.77 | 22.02 | 17.81 | 6.36 | 7.68 |
| vl50_single_1 | 41.70 | 9.33 | 32.26 | 20.29 | 6.63 | 7.81 |
| sg50_pair_1 | 37.91 | 2.18 | 35.68 | 33.23 | 11.92 | 14.98 |
| vl50_pair_0 | 57.62 | 17.11 | 40.43 | 33.86 | 12.24 | 13.12 |
| sg50_triple_0 | 55.04 | 2.56 | 52.43 | 48.73 | 17.30 | 22.23 |
| vl50_triple_2 | 80.69 | 23.96 | 56.68 | 48.41 | 17.72 | 18.30 |
| sg50_large_2 | 200.29 | 11.20 | 189.03 | 188.27 | 140.31 | 33.13 |
| vl50_large_0 | 272.31 | 68.59 | 203.66 | 196.21 | 141.30 | 32.88 |
| sg50_mixed_0 | 392.25 | 11.95 | 380.24 | 373.61 | 271.37 | 70.93 |
| vl50_mixed_0 | 504.25 | 95.50 | 408.68 | 397.16 | 270.56 | 69.10 |

**Host prepare** ends when the processor returns. **Vision through sync** includes remaining preparation, launches and synchronization. SGLang can defer resize to the device, so the boundary differs between stacks. Active compute is the union of kernel intervals assigned by the host CANN API launch in each window. FIA and MatMul are sums of kernel time and are already part of active compute.

* For the large JPEG, host preparation differs by 57.39 ms while FIA differs by less than 1 ms. Most of the gap is before the tower. In the independent unprofiled samples, host preparation medians were 11.66 and 69.03 ms.
* For three small images, SGLang spent 48.73 ms in active compute versus 48.41 ms for vLLM Ascend. Faster preparation explains most of the lower total latency. The results do not establish a lead for every kernel.

After extraction run `python verify.py` with Python 3.10 or newer. It recomputes the percentiles, checks the output hashes across launches, rebuilds all 30 windows from the original databases and checks each screenshot against its digest. The archive includes the profiler databases, trace JSON, kernel details, operator statistics and profiler configuration. Model weights and input images are excluded.

## Original MindStudio Insight timelines

**574 × 424 JPEG · 52 ms window**

SGLang · `sg50_single_1` · 23.84 ms

![SGLang sg50_single_1 in MindStudio Insight](sg50-single.png)

vLLM Ascend · `vl50_single_1` · 41.70 ms

![vLLM Ascend vl50_single_1 in MindStudio Insight](vl50-single.png)

**Two small JPEGs · 72 ms window**

SGLang · `sg50_pair_1` · 37.91 ms

![SGLang sg50_pair_1 in MindStudio Insight](sg50-pair.png)

vLLM Ascend · `vl50_pair_0` · 57.62 ms

![vLLM Ascend vl50_pair_0 in MindStudio Insight](vl50-pair.png)

**Three small JPEGs · 101 ms window**

SGLang · `sg50_triple_0` · 55.04 ms

![SGLang sg50_triple_0 in MindStudio Insight](sg50-triple.png)

vLLM Ascend · `vl50_triple_2` · 80.69 ms

![vLLM Ascend vl50_triple_2 in MindStudio Insight](vl50-triple.png)

**2400 × 1700 JPEG · 338 ms window**

SGLang · `sg50_large_2` · 200.29 ms

![SGLang sg50_large_2 in MindStudio Insight](sg50-large.png)

vLLM Ascend · `vl50_large_0` · 272.31 ms

![vLLM Ascend vl50_large_0 in MindStudio Insight](vl50-large.png)

**Large + portrait + wide · 626 ms window**

SGLang · `sg50_mixed_0` · 392.25 ms

![SGLang sg50_mixed_0 in MindStudio Insight](sg50-mixed.png)

vLLM Ascend · `vl50_mixed_0` · 504.25 ms

![vLLM Ascend vl50_mixed_0 in MindStudio Insight](vl50-mixed.png)
