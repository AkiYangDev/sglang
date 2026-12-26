# DeepSeek V4.1 on Ascend 910C · SGLang main, #59860 and vLLM Ascend

[Chinese analysis](https://github.com/AkiYangDev/sglang/issues/49) · [Three original profiler databases, kernel data, all screenshots and verification scripts](MindStudio-910C.zip) · [Optional trace_view.json exports](Trace-JSON.zip)

## Image bytes to synchronized visual embeddings

Each observation covers a whole request with one to three images. P50 and nearest-rank P95 use 40 unprofiled samples per case per engine. Both reductions compare the PR configuration with the named baseline. A lower latency is better.

| Input | main P50 (ms) | vLLM Ascend P50 (ms) | #59860 P50 (ms) | vs main | vs vLLM Ascend |
| --- | ---: | ---: | ---: | ---: | ---: |
| single | 44.55 | 32.99 | **20.03** | 55.0% | 39.3% |
| dog | 44.60 | 32.99 | **20.01** | 55.1% | 39.3% |
| png | 48.77 | 37.15 | **21.58** | 55.7% | 41.9% |
| odd | 44.30 | 33.13 | **20.17** | 54.5% | 39.1% |
| pair | 88.09 | 54.27 | **37.13** | 57.8% | 31.6% |
| triple | 132.74 | 80.32 | **52.98** | 60.1% | 34.0% |
| large | 268.89 | 269.44 | **201.01** | 25.2% | 25.4% |
| largepng | 332.91 | 336.11 | **225.62** | 32.2% | 32.9% |
| bigpair | 400.15 | 394.56 | **296.15** | 26.0% | 24.9% |
| mixed | 533.73 | 505.77 | **389.95** | 26.9% | 22.9% |

| Input | main P95 (ms) | vLLM Ascend P95 (ms) | #59860 P95 (ms) | vs main | vs vLLM Ascend |
| --- | ---: | ---: | ---: | ---: | ---: |
| single | 45.88 | 33.17 | **20.09** | 56.2% | 39.4% |
| dog | 45.30 | 33.18 | **20.15** | 55.5% | 39.3% |
| png | 49.88 | 37.42 | **21.72** | 56.5% | 42.0% |
| odd | 44.93 | 33.29 | **20.30** | 54.8% | 39.0% |
| pair | 90.94 | 56.35 | **37.30** | 59.0% | 33.8% |
| triple | 135.81 | 83.22 | **53.44** | 60.7% | 35.8% |
| large | 275.52 | 274.47 | **203.23** | 26.2% | 26.0% |
| largepng | 340.11 | 340.74 | **228.72** | 32.8% | 32.9% |
| bigpair | 411.86 | 401.41 | **297.14** | 27.9% | 26.0% |
| mixed | 541.28 | 510.89 | **393.42** | 27.3% | 23.0% |

## Revisions and boundaries

* **main53** used [SGLang main a5a5e3a71d](https://github.com/sgl-project/sglang/commit/a5a5e3a71d9805be8b2037fcaf12f564832e3487) without the PR. The automatic processor selected Rust and the original ViT ran per image.
* **pr53** used the same main with [#59860 at 995857af01](https://github.com/sgl-project/sglang/commit/995857af017a051ae91ee5fc9ebe90f5cf618cf0) merged locally. The resulting Git tree was `8adf2de9d7a16bd4acf7ccbdc92e161edae5abc0`. Only 12 Python runtime files changed. Device resize and vision block fusion were enabled. Both SGLang builds had the same Rust extension and the same [optional NPU package sources](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90) available. Both used PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. This compares main with the enabled PR configuration, including preprocessing and fusion.
* **vl53** loaded the [vLLM Ascend d07c071d2f](https://github.com/vllm-project/vllm-ascend/commit/d07c071d2fecd04d62667bf78008c6331f3a1dbf) and [vLLM 9d49a78b23](https://github.com/vllm-project/vllm/commit/9d49a78b231fb8d2a278f59806f1d506927d3a46) vision files in [vision-sources.csv](vision-sources.csv) on the installed vLLM 0.34.0 / vLLM Ascend 0.34.0rc2.dev142 runtime, retaining its ImageMediaIO. PyTorch 2.13.0, torch_npu 2.13.0.post1. This comparison includes runtime differences.

The three processes ran separately on the same logical Ascend 910C device. CANN 9.3.0.P253 B200, TP1, the same 266 checkpoint tensors and input bytes, identical CPU quota and affinity, two PyTorch CPU threads. No vision graph replay or cross-request embedding reuse. The first round ran main53, pr53, vl53. The repeat ran in reverse order. Each launch warmed up eight calls per input, measured twenty, and synchronized the device at both ends of every request. The first launch of each engine then profiled three additional requests for each of five inputs. The scope excludes serving, language prefill and generation.

Single, dog, png and odd are 574 × 424 JPEG, 424 × 574 JPEG, 574 × 424 PNG and 573 × 424 JPEG. Pair combines single and dog. Triple adds single again. Large and largepng are 2400 × 1700. Bigpair adds a 1050 × 1050 square to large. Mixed combines large, dog and 1792 × 896. All multi-image inputs use JPEG.

[Samples](samples.csv) split at processor return. Deferred device resize falls in the second stage. [Output hashes](outputs.csv) are from the first call of each input per launch, with the final call checked for exact agreement. The two SGLang configurations matched each other. The vLLM Ascend output shapes and span lengths matched, with numerical differences. Answer accuracy was outside this test.

## Verify

Extract MindStudio-910C.zip and run `python verify.py` and `python breakdown.py` with Python 3.10 or later. No NPU is needed. The JSON export is optional. Each original database can be opened separately in MindStudio Insight 26.3.0.

The white outline marks the median-duration profiled request of three for each input and engine. The labels give the selected request duration and the full viewport width separately. Do not substitute profiled durations for the unprofiled percentiles. Kernel assignments use the CANN host launch timestamp. Active compute merges overlapping intervals. Operator sums exclude the gaps between kernels.

For layer 16 of the selected single JPEG request, the RoPE group includes the tasks strictly between QKV projection and FIA. The residual group shows the first residual connection after attention output projection. The activation group uses the tasks between the two MLP projections. The 32-layer residual sums include both connections in every block and exclude the initial normalization. [Per-request task groups](task-groups.csv) · [Layer 16 anchors](kernel-shots.csv) · [Earlier two-engine run](previous.md)

## Original Insight screenshots

### single

SGLang main · `main53_single_2` · request 53.58 ms · window 67 ms

![SGLang main single · MindStudio Insight](main53-single.png)

vLLM Ascend · `vl53_single_1` · request 40.60 ms · window 67 ms

![vLLM Ascend single · MindStudio Insight](vl53-single.png)

main + #59860 · `pr53_single_1` · request 22.42 ms · window 67 ms

![main + #59860 single · MindStudio Insight](pr53-single.png)

### pair

SGLang main · `main53_pair_2` · request 106.34 ms · window 133 ms

![SGLang main pair · MindStudio Insight](main53-pair.png)

vLLM Ascend · `vl53_pair_2` · request 57.48 ms · window 133 ms

![vLLM Ascend pair · MindStudio Insight](vl53-pair.png)

main + #59860 · `pr53_pair_2` · request 37.88 ms · window 133 ms

![main + #59860 pair · MindStudio Insight](pr53-pair.png)

### triple

SGLang main · `main53_triple_1` · request 157.75 ms · window 198 ms

![SGLang main triple · MindStudio Insight](main53-triple.png)

vLLM Ascend · `vl53_triple_0` · request 81.16 ms · window 198 ms

![vLLM Ascend triple · MindStudio Insight](vl53-triple.png)

main + #59860 · `pr53_triple_0` · request 55.01 ms · window 198 ms

![main + #59860 triple · MindStudio Insight](pr53-triple.png)

### large

SGLang main · `main53_large_2` · request 267.30 ms · window 335 ms

![SGLang main large · MindStudio Insight](main53-large.png)

vLLM Ascend · `vl53_large_1` · request 272.69 ms · window 335 ms

![vLLM Ascend large · MindStudio Insight](vl53-large.png)

main + #59860 · `pr53_large_2` · request 199.41 ms · window 335 ms

![main + #59860 large · MindStudio Insight](pr53-large.png)

### mixed

SGLang main · `main53_mixed_0` · request 542.49 ms · window 679 ms

![SGLang main mixed · MindStudio Insight](main53-mixed.png)

vLLM Ascend · `vl53_mixed_1` · request 508.21 ms · window 679 ms

![vLLM Ascend mixed · MindStudio Insight](vl53-mixed.png)

main + #59860 · `pr53_mixed_2` · request 388.85 ms · window 679 ms

![main + #59860 mixed · MindStudio Insight](pr53-mixed.png)

### rope

SGLang main · 29 tasks, sum 298.29 µs · selected 12.22 µs · window 1280 µs

![SGLang main rope · MindStudio Insight](main53-rope.png)

vLLM Ascend · 9 tasks, sum 84.52 µs · selected 22.62 µs · window 1280 µs

![vLLM Ascend rope · MindStudio Insight](vl53-rope.png)

main + #59860 · 1 tasks, sum 34.02 µs · selected 34.02 µs · window 1280 µs

![main + #59860 rope · MindStudio Insight](pr53-rope.png)

### norm

SGLang main · 9 tasks, sum 88.74 µs · selected 1.56 µs · window 260 µs

![SGLang main norm · MindStudio Insight](main53-norm.png)

vLLM Ascend · 2 tasks, sum 30.82 µs · selected 20.22 µs · window 260 µs

![vLLM Ascend norm · MindStudio Insight](vl53-norm.png)

main + #59860 · 1 tasks, sum 22.14 µs · selected 22.14 µs · window 260 µs

![main + #59860 norm · MindStudio Insight](pr53-norm.png)

### block

SGLang main · 1 tasks, sum 198.40 µs · selected 198.40 µs · window 2100 µs

![SGLang main block · MindStudio Insight](main53-block.png)

vLLM Ascend · 1 tasks, sum 206.34 µs · selected 206.34 µs · window 2100 µs

![vLLM Ascend block · MindStudio Insight](vl53-block.png)

main + #59860 · 1 tasks, sum 204.96 µs · selected 204.96 µs · window 2100 µs

![main + #59860 block · MindStudio Insight](pr53-block.png)
