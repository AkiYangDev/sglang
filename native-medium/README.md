# Native row sharding for a single image on Ascend 910C

[Previous revision](https://github.com/sgl-project/sglang/commit/e0e640cddb2533971ed061f35b6640020aa7e4a8) and [updated revision](https://github.com/sgl-project/sglang/commit/1e0278092d4e2094bb17884303da3882ebc9e187) of SGLang #59860. The only change to the execution policy here is for 3,600–4,899 patches on TP2 and TP4. Rows are counted **after** resizing. Splitting attention queries already starts at 3,072 patches.

Previously every rank computed QKV and the MLP for every row, then gathered attention context in each block. In the updated path, each rank keeps local residuals, computes local QKV and MLP rows, gathers K and V separately, and gathers the final rows once. The attention output projection keeps its original grid to preserve BF16 rounding. The planner checks projection eligibility before agreeing on a split.

## Single-image latency

P50 in ms on rank 0, JPEG bytes through synchronized image embeddings. Each cell shows previous → updated. Percentages use the unrounded samples. One request at a time, no embedding reuse.

| Grid (H × W) | Patches | TP2 | Reduction | TP4 | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60 × 60 | 3,600 | 50.20 → 42.42 | 15.5% | 45.04 → 41.58 | 7.7% |
| 48 × 80 | 3,840 | 52.32 → 43.92 | 16.1% | 46.76 → 42.01 | 10.2% |
| 64 × 64 | 4,096 | 56.80 → 47.52 | 16.3% | 50.38 → 42.03 | 16.6% |
| 66 × 66 | 4,356 | 62.28 → 51.94 | 16.6% | 54.18 → 42.44 | 21.7% |
| 69 × 69 | 4,761 | 69.03 → 57.35 | 16.9% | 58.68 → 42.43 | 27.7% |

Five control grids kept the same execution plan. The largest absolute P50 change was 0.28 ms at TP4, 61 × 59 (3,599 patches). Controls have fewer samples and only check for large regressions.

## Measurement

* Ascend 910C, CANN 9.3.0.P253 B200, PyTorch 2.15.0, torch_npu 2.15.0.dev20261120. DeepSeek V4.1 1214 vision and aligner weights, BF16. Native Ascend attention, NPU image preprocessing, graph capacity zero and fusion off.
* A distributed vision harness loaded both planner and tower implementations in the same process per rank with shared weights. It used the image processor, `encode_images_parallel` and `encode_image_spans` with HCCL for device communication and a Gloo CPU group. It excludes HTTP, scheduling, text prefill and decoding.
* Each target JPEG was prepared once from the same photo at 14 pixels per grid side unit, quality 91. Each call processed the bytes again. Synchronize the device and barrier before starting the timer, then synchronize after encoding. Check equality outside the timed interval.
* [samples.csv](samples.csv) includes all ranks. Arm 0 is the previous version and arm 1 the update. Each grid starts with four warmup calls in ABBA order, followed by the same order for 20 measurements per arm (six for controls). All 1,800 rank outputs including warmups matched the corresponding previous output with `torch.equal`. Run `python verify.py` to check the samples and print medians.

## Why the threshold depends on TP size

[Preliminary probes](probe.csv) forced row splitting down to 3,072 patches. These are separate rank-0 runs with six to twelve samples per arm. At TP4, 48 × 64 took 39.47 → 40.67 ms and 56 × 56 took 40.41 → 40.81 ms. The first profitable square grid tested was 60 × 60. On two TP8 device groups, 64 × 64 took 76.54 → 80.97 ms and 47.31 → 44.26 ms respectively. Both groups regressed at 60 × 60. TP8 keeps its previous 4,900-patch cutoff. Interconnect and host placement can affect the crossover.

## TP4 device trace at 64 × 64

[profile.csv](profile.csv) contains three windows per arm from a separate rank-0 torch_npu Level 1 capture. The inputs were already preprocessed. Each window includes a final synchronization. Compute durations sum tasks joined by globalTaskId, and communication durations sum HCCL events within the window. Each value below is the median of three sums. Kernel and collective timings can overlap.

| Measurement | Previous | Updated |
| --- | ---: | ---: |
| QKV and MLP, 96 calls | MatMulV3, 14.01 ms | GroupedMatmul, 4.37 ms |
| All compute tasks, including those projections | 43.43 ms | 25.74 ms |
| AllGatherV | 32 calls, 1.92 ms | 65 calls, 12.29 ms |
| Profiled host range | 47.69 ms | 48.81 ms |

The trace shows how much work moved from compute to communication. The profiled host range increased, so use the separate unprofiled byte-to-embedding timings above for request latency. Subtracting the event sums would miss host dispatch and overlap.

## Precision checks

[precision.csv](precision.csv) covers blocks 0, 4, …, 28. For each block and each of QKV, MLP up and MLP down, a BF16 random input used a 4,900-row grouped projection as the reference. Each full linear projection at 3,584–4,900 rows and each unique local grouped projection length for TP2/4/8 was compared with the corresponding reference prefix. All 60,216 comparisons had zero differing elements. These probes complement the embedding checks and cover only the tested runtime, shapes and weights.
