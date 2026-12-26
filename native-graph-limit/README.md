# Keep native image sharding above the local graph limit

On Ascend 910C the local ViT graph cache admits at most 3,072 patches per image. With graph capacity enabled the previous revision also kept larger grids whole, even though they always ran eagerly. The new check leaves graph-sized images alone and lets oversized images use the existing eager TP schedule. It does not enable graph capture by default.

## Measurement

DeepSeek-V4.1-Flash-1214 vision weights, Ascend 910C, CANN 9.3.0.P250 B221, native BF16, NPU preprocessing, no block fusion. Both arms use two graph slots per rank, task queue mode 1 and the same JPEG bytes. The harness loads PR revisions `1e38fde694da7ecdac5e895098f44c463328ecc9` and `2bbc88d2d128df70c3c2b64f435d49c5e610137e` over a common main snapshot `9d8a164d88e85f2a8052e956be6fa121bbd9713f`. The only subsequent main changes at `b715226f73` were repository guidance files.

One request per group at a time, all image embedding cache misses. The timer starts after the rank barrier, includes JPEG processing and distributed vision encoding, and stops after NPU synchronization. This exercises the attention groups used by `--mm-enable-dp-encoder` directly. No HTTP or language model. Eight warmup calls, then ABBA interleaving. See [rank0.csv](rank0.csv) for the grid order, calls per arm and P50. The [samples](samples.csv) include all ranks. Graphs remain resident between cases. Cat, dog and catagain use the same patch count with different content or orientation. Edge is exactly 3,072 patches.

## P50 in milliseconds

Before → after (latency reduction) on rank 0. Independent column medians need not add up to the total.

| JPEG inputs | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| cat | 28.09 → 28.03 (0.2%) | 27.90 → 27.92 (-0.1%) | 27.85 → 27.79 (0.2%) |
| catagain | 28.33 → 28.25 (0.3%) | 28.31 → 28.49 (-0.6%) | 28.34 → 28.34 (0.0%) |
| dog | 27.85 → 27.84 (0.0%) | 27.82 → 28.03 (-0.8%) | 28.00 → 27.93 (0.2%) |
| edge | 50.81 → 50.81 (0.0%) | 50.73 → 50.80 (-0.1%) | 50.86 → 50.77 (0.2%) |
| large | 227.40 → 134.09 (41.0%) | 227.56 → 88.95 (60.9%) | 226.97 → 68.04 (70.0%) |
| limit | 92.02 → 59.72 (35.1%) | 91.84 → 49.09 (46.6%) | 92.13 → 52.22 (43.3%) |
| mid | 70.47 → 57.45 (18.5%) | 71.07 → 51.04 (28.2%) | 71.09 → 48.53 (31.7%) |
| mix | 229.22 → 228.67 (0.2%) | 227.68 → 176.20 (22.6%) | 229.44 → 143.88 (37.3%) |
| odd | 160.46 → 96.78 (39.7%) | 160.28 → 64.56 (59.7%) | 161.27 → 55.19 (65.8%) |
| square | 113.92 → 71.87 (36.9%) | 113.77 → 49.88 (56.2%) | 113.71 → 53.18 (53.2%) |
| triple | 227.76 → 154.96 (32.0%) | 227.84 → 110.60 (51.5%) | 228.32 → 95.01 (58.4%) |
| wide | 194.35 → 113.62 (41.5%) | 194.92 → 73.31 (62.4%) | 194.53 → 55.81 (71.3%) |
| widepair | 226.13 → 225.96 (0.1%) | 227.65 → 155.69 (31.6%) | 228.28 → 119.52 (47.6%) |

Before and after timing, outputs matched at zero tolerance on all ranks for every case. In widepair, triple and mix, rank 0 also dropped the first miss while other ranks kept all images. Each rank matched the expected subset.

## Separate MindStudio capture

TP4, rank 0, 2400 × 1700, prepared inputs. Median synchronized window 216.73 → 76.98 ms across three measurements per arm. There were 32 FIA launches in both paths. Median summed FIA time was 140.29 → 37.69 ms. See [operators.csv](operators.csv) for tasks starting in each region. Count each marker's wall time once. Operator times can overlap.

## Numerical checks on fixed inputs

The following candidates are diagnostics only. Each reference block still feeds its own output into the next block. We used the same 32 blocks and compared with zero tolerance.

* [Output projection](projection.csv). For the 75 × 75 grid from a 1050 × 1050 JPEG, take the first block's full attention context and split the rows into 1,406 / 1,406 / 1,406 / 1,407. Running BF16 linear separately changed 78 / 140 / 87 / 71 output elements. Keeping the local rows at their original offsets in a zero-filled full grid, projecting and slicing back matched every row. A full-size grouped matmul alone still differed in 271 elements. This is why the optimized schedule keeps the full output projection.
* [Per-operator comparisons](precision.csv). The first bad call uses zero-based indices, with -1 for an exact match. Each projection check uses the first quarter of rows. Attention layout and supplemental projection checks sample blocks 0, 15 and 31. Here small uses the cat photo. The swiglu32 comparison uses the fused result as its reference. For rms-sum the candidate uses the explicit FP32 mean of squares. The RMS checks cover all 65 calls and the MLP checks all 32. The fused SwiGLU candidate agreed with FP32 SiLU and multiplication followed by a BF16 cast in these samples. The native reference rounds SiLU to BF16 before multiplying. Keep the original rounding and the explicit FP32 RMS reduction.
