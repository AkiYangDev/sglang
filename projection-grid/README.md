# Removing projection copies and redundant attention output rows

[Previous SGLang 776ab4df10](https://github.com/AkiYangDev/sglang/commit/776ab4df10ce8f327209d443a9635aa2c10d1086) versus [new SGLang 803a8c4390](https://github.com/AkiYangDev/sglang/commit/803a8c439031a1a9896c7c4ac5b8c6d8a4de1771). Both arms used [sgl-kernel-npu da6b04c2](https://github.com/AkiYangDev/sgl-kernel-npu/commit/da6b04c2247e9132f3bc67af01fd6a532617ded9) from source. Only the candidate sends a destination to packed SiLU. [Earlier head exchange and RMSNorm measurements](previous.md) use their own baselines.

## What changed

Small grids retain full QKV and MLP down projection shapes for BF16 rounding. The local norm output and attention context occupy the same grid at different times. SiLU now writes to the rank's interval of the wider down-projection grid. This saves two copies per block.

For 8,192 through 10,240 rows on the supported 910C tower, each rank can project just its attention output rows using grouped matmul. This is an empirical interval for this device and software stack. At 6,888 rows and again at 10,369 rows, full-grid and grouped results differed in exploratory tests. Do not extrapolate the interval to arbitrary projections or hardware.

## Accuracy

- For the first attention output layer, compare a full F.linear with slices of a grouped projection of the same BF16 input for each integer row count in [8,192, 10,240]. All 2,049 comparisons were exact.
- [Per-layer checks](projection-checks.csv) cover six grid lengths, TP2/4/8, the actual row splits and all 32 sets of checkpoint weights. Each full result matched the concatenated grouped projections with zero tolerance.
- For every image case at each TP size, compare embeddings on every rank before and after timing. Check asymmetric cache misses and forced graph loss on one rank separately. All checks passed in both runs.

## Image latency

Run `python verify.py` to recompute [rank 0 medians](rank0.csv) from [per-rank samples](samples.csv) and verify [profiler windows](operators.csv). Run 1 tested the candidate before adding the upper bound. Run 2 tested the final bounded path. All inputs in both sweeps used the same decisions for local output projection.

Ascend 910C, CANN 9.3.0.P250 B221, torch 2.15.0, torch_npu 2.15.0.dev20261120, 266 DeepSeek-V4.1-Flash-1214 vision tensors, BF16 fusion and NPU image processing, two graph slots per rank. One request at a time, no embedding hits. Measure from in-memory image bytes to synchronized embeddings. Synchronize and enter a group barrier before the timer. Each arm made one correctness call, then [eight warmups](warmup.csv), then 14 or six calls per image case in ABBA order. The timer excludes queueing and text generation. Stage medians need not add up to total P50.

| Run 2, rank 0 P50 in ms | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| 574 × 424 JPEG | 20.64 → 20.60 | 16.59 → 16.18 | 16.46 → 15.76 |
| 2400 × 1700 JPEG | 122.66 → 120.67 | 77.20 → 74.68 | 54.83 → 52.35 |
| Three images including the large JPEG | 134.85 → 133.26 | 90.01 → 87.47 | 68.94 → 65.74 |

TP4 and TP8 replay head-parallel graphs on the nine single-image cases below 3,072 rows. Each case improved in both runs. The median of their individual reductions was 2.28% at TP4 and 2.65% at TP8 in run 2. TP2 small images and the two-image request skip this exchange.

## Profiling

Prepared inputs, TP4 rank 0. Sample three windows per arm independently of the latency test. Assign device tasks by start time and sum within a window before taking the median. The `native_0_*` markers label the previous fused path and `native_1_*` label the candidate. Each window includes 32 attention calls.

| Profile | Tasks per window, previous → new | Median summed device time |
| --- | --- | ---: |
| Run 1, 574 × 424 | TensorMove 66 → 2 | 0.435 → 0.019 ms |
| Run 2, 2400 × 1700 | MatMulV3 32 → 0, GroupedMatmul 96 → 128 | 10.965 → 8.777 ms |

The second sum includes the other grouped projections in both arms. Device durations may overlap. Use the image latency table for the overall effect.

## 3,072-row boundary

The 48 × 64 grid skips both the small-grid SiLU destination and the large-grid output projection. On TP8 the two six-sample runs each showed about 0.20 ms higher total latency. A [separate 64-sample repeat](edge.csv) measured TP8 P50 17.964 → 17.873 ms and TP4 20.994 → 21.064 ms. Encoder-only P50 was 15.289 → 15.193 ms and 18.320 → 18.295 ms respectively. Treat this boundary as inconclusive.
