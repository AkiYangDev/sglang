# Tesla T4 validation for [SGLang #60711](https://github.com/sgl-project/sglang/pull/60711)

This check measures the time saved after paying for image preparation, shared-memory staging, dispatch, receipt and transfer to the GPU. **Base** uses the [parent processor, pixel conversion and POSIX sender](https://github.com/sgl-project/sglang/tree/511e5c9f809ae66c0ee70c7860cf203526b2f9f8). **Stage** uses [the patch](https://github.com/sgl-project/sglang/commit/bad1abcc920da272cc7593cdf035ced2b575a189). **Pack** uses the patch's pixel preparation with the parent processor and sender. This third arm isolates how much staging adds after optimizing PIL. The receiver, input images, transport and hardware were the same.

## Final comparison

Timings are milliseconds unless marked otherwise. P50 and P95 compare the parent and the full patch. The last two columns compare sums of times, first against the parent and then against packing only. Total measured time is the sum of the individual timed intervals, excluding warmups and verification. Positive savings mean the patch took less time.

### One request, including the synchronized device copy

| Input | P50, base / patch | P95, base / patch | Parent (s) | Packing only (s) | Patch (s) | Saved vs parent | Saved vs packing only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat | 32.584 / 30.671 | 37.634 / 33.577 | 1.995 | 1.883 | 1.864 | +6.57% | +0.99% |
| Dog | 22.393 / 19.353 | 32.452 / 29.396 | 1.539 | 1.345 | 1.331 | +13.48% | +1.06% |
| Large JPEG | 128.588 / 101.046 | 210.143 / 167.537 | 8.475 | 6.843 | 6.781 | +20.00% | +0.91% |
| Cat + dog | 52.007 / 44.908 | 79.864 / 71.741 | 3.454 | 3.144 | 2.977 | +13.80% | +5.31% |
| All three | 176.046 / 141.497 | 282.730 / 230.978 | 11.557 | 9.816 | 9.396 | +18.69% | +4.27% |
| **Total** | | | **27.020** | **23.031** | **22.349** | **+17.28%** | **+2.96%** |

The sum of 300 timed requests per arm fell from 27.020 s to 22.349 s (17.28%, paired 95% bootstrap interval 16.12% to 18.34%). Packing alone took 23.031 s. Adding staging saved another 2.96% relative to that control (1.56% to 4.32%).

On the dog JPEG the full patch reduced total time by 13.48% (9.60% to 16.54%). The incremental saving from staging for this one image was 1.06% with an interval from −2.94% to +4.19%. This test does not establish a separate staging gain for that input.

[Terminal capture](single.png) · [Original output](net_single.log) · [Individual observations](net_single.json)

### Four concurrent requests between two processes

| Input | P50, base / patch | P95, base / patch | Parent (s) | Packing only (s) | Patch (s) | Saved vs parent | Saved vs packing only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat | 116.725 / 105.795 | 189.910 / 181.592 | 3.861 | 3.696 | 3.576 | +7.37% | +3.23% |
| Dog | 79.011 / 64.844 | 85.257 / 80.050 | 2.383 | 2.043 | 1.987 | +16.61% | +2.74% |
| Cat + dog | 226.367 / 166.939 | 370.043 / 284.738 | 7.717 | 5.911 | 5.622 | +27.14% | +4.88% |
| All three | 638.751 / 520.998 | 993.024 / 851.705 | 20.744 | 17.854 | 17.337 | +16.42% | +2.89% |
| **Total** | | | **34.705** | **29.504** | **28.523** | **+17.81%** | **+3.32%** |

Over 120 waves (480 requests) per arm, elapsed time fell from 34.705 s to 28.523 s (17.81%, 95% interval 15.01% to 20.40%). Staging saved 3.32% relative to packing alone (0.10% to 6.84%). This interval is close to zero at the low end. P95 for the cat and dog single-image waves rose slightly compared with packing alone. Both remained below the parent.

On the dog JPEG, the full patch saved 16.61% (13.80% to 19.04%). Staging alone added 2.74% savings over packing, with an interval of −0.87% to +6.08%.

[Terminal capture](multi.png) · [Original output](net_multi.log) · [Individual observations](net_multi.json)

### Correctness

The candidate passed all 78 standalone tests and 45 subtests on T4. [Regression output](net_reg.log) · [Terminal capture](reg.png)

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

- One Tesla T4 (15 GiB), driver 580.82.07, PyTorch 2.14.1+cu130, two PyTorch CPU threads, PIL preprocessing, local CPU transport and preprocessing cache disabled. No weights are needed. The Flash-1017 tokenizer matches the one pinned in the PR test.
- Images are the repository cat and dog JPEGs. The large JPEG was prepared once by resizing the cat to 2400 × 1700 and encoding at quality 90. The pair is cat then dog. The triple appends the large JPEG.
- The parent processor and its original PIL routine are loaded directly from source. Only the POSIX creation method of the shared sender differs, so the harness switches that method before each trial. Each block of six trials covers all permutations of the three arms once. All checks and method selection happen outside the timed intervals.
- One request starts with JPEG data URLs and ends after CUDA synchronization. It includes processing, identity finalization, SHM, request encoding, decoding, mapping and device copy in one process. Six warmups precede 60 measured trials per arm for each input.
- For four concurrent requests, the producer uses the same image processor and SGLang's `sock_send`. A second process uses `sock_recv` over local ZMQ and copies the features to CUDA. Wave time starts before image processing and ends after the last synchronized copy. Six warmup waves precede 30 measured waves per arm for each input. Summed sender time is only part of this interval.
- Each samples file maps a case to three arrays in log order (parent, full patch, packing only). The single-request columns are preparation, wrapping, codec and mapping, device copy and total. The wave columns are summed wrap and send time, then wall time.
- Run [summarize.py](summarize.py) alongside the distributed JSON and log files to verify the rounded outputs. The 95% bootstrap intervals resample corresponding trials within each input 5,000 times. They describe variation within this allocation and exclude variation across machines.
- The benchmark stops before the vision transformer. It excludes HTTP, language model execution, TTFT and generated-token throughput. The terminal screenshots display saved logs. The archives were SHA-256 checked before all percentiles were recomputed.

## Earlier staging-only check

Before the packing change we compared the parent against staging alone on another T4. The dog JPEG took 1.302 s vs 1.310 s over 60 trials (0.60% slower). The median cost of wrapping dropped from 2.167 to 0.117 ms while preparation rose from 17.506 to 19.557 ms. Across all five single-request cases we saved 1.68%. The sum of 90 four-request waves increased by 0.11%. That wave test had three cases and did not include the dog by itself. Compare the arms within each run. These measurements motivated the three-arm experiment above.

[Single output](early_single.log) · [Samples](early_single.json) · [Four-request output](early_multi.log) · [Samples](early_multi.json)

## Why limit CUDA staging to PIL?

[Earlier experiment](EXPLORATION.md) tested a wider device gate on two other T4 allocations. The GPU-resize path was inconsistent. The cat and dog pair took 12.7% longer in one run and 3.6% less in another. The final change does not stage either GPU resize or Rust outputs on CUDA. The RGB helper also skips a redundant conversion for existing RGB images. CUDA IPC and VMM also bypass staging.