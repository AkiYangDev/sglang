# Tesla T4 validation for [SGLang #60711](https://github.com/sgl-project/sglang/pull/60711)

This check measures the time saved after paying for image preparation, shared-memory staging, dispatch, receipt and transfer to the GPU. **Base** uses the [parent processor, pixel conversion and POSIX sender](https://github.com/sgl-project/sglang/tree/511e5c9f809ae66c0ee70c7860cf203526b2f9f8). **Stage** uses [the patch](https://github.com/sgl-project/sglang/commit/1b77cc200ad687e63f6c42025830d3fc0930e9d3). **Pack** uses the patch's pixel preparation with the parent processor and sender. This third arm isolates how much staging adds after optimizing PIL. The receiver, input images, transport and hardware were the same.

## Final comparison

Timings are milliseconds unless marked otherwise. P50 and P95 compare the parent and the full patch. The last two columns compare sums of times, first against the parent and then against packing only. Total measured time is the sum of the individual timed intervals, excluding warmups and verification. Positive savings mean the patch took less time.

### One request, including the synchronized device copy

| Input | P50, base / patch | P95, base / patch | Parent (s) | Packing only (s) | Patch (s) | Saved vs parent | Saved vs packing only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat | 35.685 / 33.070 | 54.384 / 50.037 | 2.434 | 2.291 | 2.236 | +8.12% | +2.37% |
| Dog | 23.969 / 20.740 | 30.291 / 24.067 | 1.480 | 1.285 | 1.277 | +13.70% | +0.62% |
| Large JPEG | 136.729 / 107.716 | 220.306 / 170.649 | 9.016 | 7.142 | 7.095 | +21.31% | +0.66% |
| Cat + dog | 56.062 / 48.982 | 85.911 / 77.319 | 3.659 | 3.366 | 3.296 | +9.93% | +2.08% |
| All three | 187.659 / 154.381 | 295.131 / 252.443 | 12.241 | 10.864 | 10.256 | +16.22% | +5.60% |
| **Total** | | | **28.831** | **24.948** | **24.160** | **+16.20%** | **+3.16%** |

Over 300 requests per arm the patch saved 16.20% against the parent (95% paired bootstrap interval 14.75% to 17.57%). Staging saved 3.16% relative to packing only (1.61% to 4.58%). All five P50 and P95 figures improved against the parent.

On the dog JPEG the full patch saved 13.70% (12.08% to 15.31%). The additional saving with staging was 0.62% (−1.65% to +3.08%). Its P95 rose from 23.930 ms with packing alone to 24.067 ms with both changes. The data do not establish a separate staging gain for this image.

[Terminal capture](single.png) · [Original output](net_single.log) · [Individual observations](net_single.json)

### Four concurrent requests between two processes

| Input | P50, base / patch | P95, base / patch | Parent (s) | Packing only (s) | Patch (s) | Saved vs parent | Saved vs packing only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat | 125.893 / 114.279 | 216.017 / 200.375 | 4.293 | 4.012 | 3.884 | +9.53% | +3.19% |
| Dog | 86.506 / 72.748 | 141.335 / 119.326 | 2.978 | 2.644 | 2.595 | +12.85% | +1.84% |
| Cat + dog | 238.470 / 182.089 | 354.081 / 308.707 | 7.915 | 6.404 | 6.150 | +22.30% | +3.97% |
| All three | 679.143 / 574.962 | 1154.680 / 982.009 | 22.065 | 19.898 | 19.139 | +13.26% | +3.81% |
| **Total** | | | **37.251** | **32.958** | **31.768** | **+14.72%** | **+3.61%** |

Over 120 waves (480 requests) per arm, elapsed time fell by 14.72% against the parent (95% paired bootstrap interval 10.86% to 18.39%). Staging saved 3.61% against packing only with an interval of −0.27% to +7.47%. That interval includes zero. Cat P95 was 193.344 ms with packing alone and 200.375 ms with both changes, below the parent at 216.017 ms.

On the dog JPEG the full change saved 12.85% (9.66% to 15.83%). Staging's incremental result was 1.84% (−2.74% to +6.02%).

[Terminal capture](multi.png) · [Original output](net_multi.log) · [Individual observations](net_multi.json)

### Correctness

The patch passed 79 standalone tests and 49 subtests on T4. [Regression output](net_reg.log) · [Terminal capture](reg.png)

The single-request test compares GPU tensors, token IDs, offsets and grid sizes for every trial. Each request also round-trips the CUDA tensors to CPU for equality checks after timing. The two-process test compares received values and metadata with a reference for the same workload after the CUDA synchronization timestamp. Both tests check shared-memory cleanup.

### Reproduction

Use a Linux CUDA development environment with the PR checked out. Save [net_t4.py](net_t4.py) and [net_ipc.py](net_ipc.py) together and set `PROBES` to that directory. Run from the checkout root with the parent commit available.

```bash
export PYTHONPATH="$PWD/python:$PYTHONPATH"
export IMAGES="$PWD/examples/frontend_language/quick_start/images"
export PARENT="$(mktemp -d)"
base=511e5c9f809ae66c0ee70c7860cf203526b2f9f8
git show "$base:python/sglang/srt/multimodal/processors/deepseek_v41.py" > "$PARENT/deepseek_v41.py"
git show "$base:python/sglang/srt/multimodal/deepseek_v41_image_processing.py" > "$PARENT/deepseek_v41_image_processing.py"
git show "$base:python/sglang/srt/managers/mm_utils.py" > "$PARENT/mm_utils.py"
export TOKENIZER_JSON="$(python3 -c 'from huggingface_hub import hf_hub_download as get; print(get("deepseek-ai/DeepSeek-V4.1-Flash-1017","tokenizer.json",revision="1bae0e1088993b9b82de08f59de5be5a34e42170"))')"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
SAMPLES=net_single.json python3 -u "$PROBES/net_t4.py"
SAMPLES=net_multi.json python3 -u "$PROBES/net_ipc.py"
```

- One Tesla T4 (15 GiB), driver 580.82.07, PyTorch 2.14.1+cu130, two PyTorch CPU threads, PIL preprocessing, local CPU transport and preprocessing cache disabled. No weights are needed. The tokenizer matches the one pinned in the PR test.
- Images are the repository cat and dog JPEGs. The large JPEG was prepared once by resizing the cat to 2400 × 1700 and encoding at quality 90. The pair is cat then dog. The triple appends the large JPEG.
- The parent processor and its original PIL routine are loaded directly from source. Only the POSIX creation method of the shared sender differs, so the harness switches that method before each trial. Each block of six trials covers all permutations of the three arms once. All checks and method selection happen outside the timed intervals.
- One request starts with JPEG data URLs and ends after CUDA synchronization. It includes processing, identity finalization, SHM, request encoding, decoding, mapping and device copy in one process. Six warmups precede 60 measured trials per arm for each input.
- For four concurrent requests, the producer uses the same image processor and SGLang's `sock_send`. A second process uses `sock_recv` over local ZMQ and copies the features to CUDA. Wave time starts before image processing and ends after the last synchronized copy. Six warmup waves precede 30 measured waves per arm for each input. Summed sender time is only part of this interval.
- Each samples file maps a case to three arrays in log order (parent, full patch, packing only). The single-request columns are preparation, wrapping, codec and mapping, device copy and total. The wave columns are summed wrap and send time, then wall time.
- Run [summarize.py](summarize.py) alongside the distributed JSON and log files to verify the rounded outputs. The 95% bootstrap intervals resample corresponding trials within each input 5,000 times. They describe variation within this allocation and exclude variation across machines.
- The benchmark stops before the vision transformer. It excludes HTTP, language model execution, TTFT and generated-token throughput. The terminal screenshots display saved logs. The archives were SHA-256 checked before all percentiles were recomputed.

### Shared-memory rollback

[Reproducer](leak.py) · [Terminal](leak.png) · [Before](before.log) · [After](after.log)

The probe runs with the same package setup on the previous [bad1abcc revision](https://github.com/sgl-project/sglang/commit/bad1abcc920da272cc7593cdf035ced2b575a189) and the final revision. It injects a failure in `resource_tracker.register`, checks for the source name, then removes any leftover name belonging to that probe. It found a leftover in the earlier code and none after the change.

### Additional controls

- [CUDA resize comparison](resize_check.py) · [Raw output](resize_check.log). Run `python3 "$PROBES/resize_check.py"` with the same environment as the benchmark. Both JPEGs, four PIL modes and three sizes each gave identical input pixels, resize parameters, grids and CUDA BF16 results against the parent.
- [Combined regression](merged.log) · [Terminal](combined.png). The same standalone test selection passed 102 tests and 68 subtests after merging [#59860 at 250dbda0ea](https://github.com/sgl-project/sglang/commit/250dbda0ea99e68253f174cb7ef5d85f9dd9e210) locally. The 15 Python runtime and processor-test files added or modified by the merge were verified against the merged tree. This run used the T4 environment. It did not exercise Ascend kernels.

## Why limit CUDA staging to PIL?

[Earlier experiment](https://github.com/AkiYangDev/sglang/blob/af2618064589f503734018784cee00b80a7aaeba/EXPLORATION.md) tested a wider device gate on two other T4 allocations. The [previous three-arm comparison](https://github.com/AkiYangDev/sglang/tree/af2618064589f503734018784cee00b80a7aaeba) also contains the staging-only results before the PIL change. The GPU-resize path was inconsistent. The cat and dog pair took 12.7% longer in one run and 3.6% less in another. The final change does not stage either GPU resize or Rust outputs on CUDA. The RGB helper also skips a redundant conversion for existing RGB images. CUDA IPC and VMM also bypass staging.