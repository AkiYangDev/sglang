# Reusing row attention buffers on Ascend 910C

[Previous SGLang revision](https://github.com/sgl-project/sglang/commit/dc2ed20d490ba7e0c2a13e7867b37c2b8533e76d) → [candidate](https://github.com/sgl-project/sglang/commit/370865e9484d99e3a4f0dda49446a06f152d0013) in [#59860](https://github.com/sgl-project/sglang/pull/59860). Both arms used the same [#1291 operator code](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90). The native arm ran without ViT fusion.

## What changed

FIA writes straight to the local rows of the output projection grid. K/V tensors and communication buffers live for one forward on the caller's stream. Each block finishes reading them before the next block reuses them. The native and fused row paths now share this code. The projection still uses its original row count and BF16 arithmetic. Head-parallel replay uses its existing exchange.

With TP2 we gather K and V separately. With more ranks we can send token-major K/V pairs once per block. Packing adds a transpose and an extra buffer, so we limit it to a mean payload of 6 MiB per rank. The numerator is the full K/V tensor size. Using local lengths would let ranks disagree at an uneven split.

### How we chose the limit

[Exchange experiment](exchange.csv) compares the previous version (0), paired K/V (1) and separate gathers (2) on the native path. Each trial alternated 0–1–2 and 2–1–0. Exclude indices 0–5 for the 12 samples per arm. The key identifies the source image, while h and w give the actual grid after preprocessing.

| TP | Grid | Average K/V per rank | Paired P50 ms | Separate P50 ms |
| ---: | --- | ---: | ---: | ---: |
| 4 | 64 × 64 | 4 MiB | 37.91 | 39.27 |
| 4 | 64 × 88 | 5.5 MiB | 47.34 | 47.17 |
| 4 | 80 × 88 | 6.875 MiB | 61.27 | 60.79 |
| 4 | 78 × 110 | 8.38 MiB | 77.35 | 76.83 |
| 8 | 78 × 110 | 4.19 MiB | 56.94 | 57.26 |

This is a measured heuristic. On TP4 the final run includes 64 × 96 at the limit and 65 × 95 just above it. Larger TP4 inputs avoid both the extra receive buffer and the unpacking copy.

## Reading the timelines

[Profile samples](profile.csv) come from a separate torch_npu capture with three marked windows per arm on rank 0. Each window covers prepared inputs through synchronized embeddings. Median times in ms include profiler overhead. Device work can overlap communication. The counts below distinguish launches from elapsed time.

| TP4 window | TensorMove | aten::empty | HCCL calls | HCCL ms | Window ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native 64 × 64 | 32 → 0 | 66 → 6 | 65 → 33 | 12.33 → 7.31 | 46.58 → 42.19 |
| Fused 55 × 55 | 32 → 0 | 68 → 40 | 33 → 33 | 6.69 → 6.79 | 33.93 → 30.35 |

The fused baseline already exchanged pairs. Its aten::as_strided count fell from 303 to 179. FIA device time was nearly unchanged (5.97 → 5.92 ms). The change reduces host setup and copying. In the CSV, compute_ms sums compute task durations and projection_ms covers GroupedMatmul only.

## Unprofiled JPEG-to-embedding latency

DeepSeek V4.1 Flash 1214, same 266 vision tensors, CANN 9.3.0.P253 B200, PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. One request at a time, one resized photo per grid encoded as JPEG at quality 91. Timings include NPU-backed preprocessing, ViT, alignment, assembly and synchronization. The benchmark calls the encoder directly without the scheduler embedding cache, graph replay, HTTP or text generation. Independent TP groups used disjoint devices and CPU sets on the same host.

After a reference pass we ran ABBA blocks, dropping the first block. P50 is the rank-zero median. P95 uses nearest rank. There are 24 samples per native arm and 20 per fused arm (6 for the 51 × 53 control). Small controls can use the same path on both revisions. Positive savings mean lower P50. P95 varies, and several grids see little change or a small regression.

| Mode | TP | Patch grid | Old P50 ms | New P50 ms | Saving | Old P95 ms | New P95 ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| native | 2 | 55x55 | 40.62 | 38.55 | +5.1% | 41.16 | 39.50 |
| native | 2 | 60x60 | 43.47 | 42.61 | +2.0% | 46.94 | 44.74 |
| native | 2 | 64x64 | 47.49 | 47.24 | +0.5% | 47.61 | 47.71 |
| native | 2 | 70x70 | 59.08 | 58.96 | +0.2% | 59.38 | 59.39 |
| native | 2 | 64x88 | 68.03 | 67.88 | +0.2% | 68.39 | 68.42 |
| native | 2 | 78x110 | 122.68 | 122.27 | +0.3% | 123.10 | 122.55 |
| fused | 2 | 52x52 | 30.09 | 27.82 | +7.5% | 34.07 | 32.20 |
| fused | 2 | 55x55 | 32.84 | 30.64 | +6.7% | 33.74 | 31.51 |
| fused | 2 | 64x64 | 39.08 | 38.83 | +0.7% | 40.92 | 39.67 |
| fused | 2 | 70x70 | 50.01 | 49.73 | +0.6% | 50.46 | 49.93 |
| fused | 2 | 64x88 | 58.60 | 58.43 | +0.3% | 59.14 | 58.82 |
| fused | 2 | 78x110 | 109.00 | 108.84 | +0.1% | 109.28 | 109.25 |
| fused | 2 | 48x63 | 33.86 | 31.58 | +6.7% | 34.31 | 31.79 |
| fused | 2 | 51x53 | 35.98 | 35.97 | +0.0% | 36.20 | 36.12 |
| native | 4 | 55x55 | 39.87 | 39.85 | +0.1% | 41.52 | 41.67 |
| native | 4 | 60x60 | 40.79 | 37.48 | +8.1% | 45.52 | 42.70 |
| native | 4 | 64x64 | 41.18 | 38.14 | +7.4% | 44.55 | 43.90 |
| native | 4 | 70x70 | 46.95 | 42.58 | +9.3% | 53.65 | 55.31 |
| native | 4 | 64x88 | 47.02 | 47.01 | +0.0% | 51.11 | 51.98 |
| native | 4 | 64x96 | 55.99 | 56.17 | -0.3% | 66.77 | 66.94 |
| native | 4 | 65x95 | 53.15 | 53.09 | +0.1% | 58.53 | 56.72 |
| native | 4 | 80x88 | 61.06 | 60.97 | +0.1% | 84.95 | 75.67 |
| native | 4 | 78x110 | 76.98 | 76.66 | +0.4% | 88.93 | 88.64 |
| fused | 4 | 52x52 | 30.28 | 27.34 | +9.7% | 35.00 | 33.20 |
| fused | 4 | 55x55 | 30.78 | 27.80 | +9.7% | 35.84 | 33.44 |
| fused | 4 | 64x64 | 31.43 | 28.47 | +9.4% | 36.10 | 34.33 |
| fused | 4 | 70x70 | 33.84 | 34.03 | -0.6% | 36.17 | 34.35 |
| fused | 4 | 64x88 | 39.54 | 39.50 | +0.1% | 42.20 | 43.00 |
| fused | 4 | 64x96 | 43.64 | 43.69 | -0.1% | 43.92 | 44.00 |
| fused | 4 | 65x95 | 45.48 | 44.93 | +1.2% | 46.12 | 45.39 |
| fused | 4 | 80x88 | 53.07 | 52.56 | +1.0% | 53.36 | 53.07 |
| fused | 4 | 78x110 | 66.57 | 65.93 | +1.0% | 67.51 | 66.12 |
| fused | 4 | 48x63 | 31.59 | 28.65 | +9.3% | 36.14 | 31.91 |
| fused | 4 | 51x53 | 35.73 | 35.77 | -0.1% | 36.11 | 36.04 |
| native | 8 | 55x55 | 38.60 | 38.62 | -0.1% | 39.22 | 41.04 |
| native | 8 | 60x60 | 42.73 | 42.68 | +0.1% | 44.44 | 46.63 |
| native | 8 | 64x64 | 47.68 | 47.62 | +0.1% | 47.87 | 47.86 |
| native | 8 | 70x70 | 44.25 | 40.61 | +8.2% | 49.51 | 45.98 |
| native | 8 | 64x88 | 44.89 | 41.24 | +8.1% | 49.60 | 46.12 |
| native | 8 | 78x110 | 58.49 | 58.02 | +0.8% | 59.19 | 61.71 |
| fused | 8 | 52x52 | 32.65 | 29.12 | +10.8% | 35.47 | 32.31 |
| fused | 8 | 55x55 | 32.27 | 29.07 | +9.9% | 36.63 | 29.23 |
| fused | 8 | 64x64 | 32.38 | 29.23 | +9.7% | 38.18 | 34.07 |
| fused | 8 | 70x70 | 32.96 | 30.08 | +8.8% | 37.44 | 35.12 |
| fused | 8 | 64x88 | 34.59 | 31.86 | +7.9% | 36.77 | 35.85 |
| fused | 8 | 78x110 | 47.38 | 47.23 | +0.3% | 48.55 | 48.60 |
| fused | 8 | 48x63 | 31.85 | 28.66 | +10.0% | 37.02 | 28.82 |
| fused | 8 | 51x53 | 36.55 | 36.50 | +0.1% | 36.84 | 36.82 |

All 10,056 eager and 560 graph-enabled rank comparisons passed torch.equal against the old eager output, including warmups. Graph checks include admission, capture and replay where eligible. The graph count is the observed cache size. The exchange sweep contributed 4,872 further comparisons, counted separately.

Run `python verify.py` in this directory to recompute [the summary](summary.csv) from [rank samples](samples.csv) and check [graph flags](graphs.csv). Arm 0 is the previous version and arm 1 is the candidate. The CSV files contain equality flags from the device runs.
