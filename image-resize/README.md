# Resizing images on Ascend 910C

[Previous SGLang 803a8c4390](https://github.com/AkiYangDev/sglang/commit/803a8c439031a1a9896c7c4ac5b8c6d8a4de1771) and [updated SGLang d27371ca17](https://github.com/AkiYangDev/sglang/commit/d27371ca1706b9a5d0e5aebe8e8398680b22b423) shared [sgl-kernel-npu fed157c2](https://github.com/AkiYangDev/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90). The runtime loaded both preprocessors from source and selected the corresponding implementation for every call. Both used the same vision tower code, JPEG decoder and resize plan.

Run `python verify.py` to recompute [rank 0 medians](rank0.csv) from [all rank samples](samples.csv) and check the [device intervals](preprocess.csv) against [operator counts](operators.csv). The two runs were separate processes. Their absolute latencies vary. Compare the two arms within each run.

## Scope

- Ascend 910C, CANN 9.3.0.P250 B221, torch 2.15.0, torch_npu 2.15.0.dev20261120, 266 DeepSeek-V4.1-Flash-1214 vision tensors, BF16 fused blocks, two graph slots, NPU preprocessing. One request per group at a time. All embeddings were cache misses. No serving queue, network or text generation.
- Start with JPEG bytes in memory. Stop when the vision embeddings are synchronized. Each timed call follows device synchronization and a group barrier. Use ABBA ordering after a correctness check and [eight warmup calls per arm](warmup.csv). Run 1 used 14 or six samples per arm. Run 2 used 24 per arm with resizing and eight for controls.
- Check both prepared patch tensors and final embeddings at zero tolerance on each rank. Repeat the embedding check after timing. Exercise mismatched cache misses and forced graph eviction on one rank. All 39 cases per run passed. Performance samples exclude the correctness checks.
- The resized inputs are cat (574 × 424), dog (424 × 574), odd (573 × 424), tiny (224 × 224), large (2400 × 1700), pair (cat, dog) and triple (cat, large, dog). The other six inputs already fit their grids. Grids are patch rows × columns.

## Image latency

Rank 0 P50 in milliseconds, previous → updated, run 2.

| JPEG input | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| 574 × 424 | 20.57 → 20.50 | 15.98 → 15.72 | 15.84 → 15.73 |
| 2400 × 1700 | 121.39 → 118.37 | 74.90 → 71.91 | 52.69 → 49.57 |
| Three images | 134.26 → 131.30 | 87.36 → 84.97 | 66.22 → 63.95 |

The large JPEG improved at TP8 in both runs (52.53 → 49.42 ms and 52.69 → 49.57 ms). Of the 21 cases requiring resize, 20 improved in run 1 and all 21 improved in run 2. The first TP2 cat run rose by 0.05 ms. The already aligned controls moved in both directions.

## Separate TP4 profiles

Each profile uses three rank 0 windows per arm with decoded pixels ready. The existing markers `native_0_*` and `native_1_*` denote the previous and updated paths. Both retained 32 attention calls. For each window, locate the first device compute task and the first patch-projection matmul on the same stream. Count the compute tasks preceding the matmul, and subtract the two start times. This interval includes device idle gaps and excludes host JPEG decode. The task sum in the CSV excludes those gaps.

| Image | Compute tasks before patch projection | Median elapsed time |
| --- | ---: | ---: |
| 2400 × 1700, run 1 | 68 → 16 | 4.299 → 1.708 ms |
| 574 × 424, run 2 | 48 → 14 | 0.994 → 0.672 ms |

The new kernel replaces per-tap gathers and arithmetic with a single fixed-point pass for each changed axis. It shares each source index and coefficient across a contiguous segment of a row. It rounds and clamps to bytes before processing the other axis. The horizontal pass uses FP16 only for transposing bytes, which are exactly representable. Padding uses replicated gray bytes in an int32 word and trims the final word if needed. On the large JPEG, median Fill time fell from 0.747 to 0.011 ms. The image timings above include all three changes.
