# Earlier changes to Ascend 910C graph replay

### Head exchange on Ascend 910C

With fused blocks and graph replay, pack QKV by destination and write received context directly into the projection grid. Both layouts warm up at startup. Earlier wheels use PyTorch copies.

[Two runs, rank samples and verification](https://github.com/AkiYangDev/sglang/tree/4325e596bba925decad11539f89a2123e9f9bc33/head-layout). Compare `497c17a173` → `776ab4df10` with kernels `9634c2c7` and the same 266 tensors. CANN 9.3.0.P250 B221, NPU preprocessing, two graph slots, one request at a time, no embedding hits. Rank 0 P50 in ms from image bytes to synchronized embeddings. Final run, 14 samples per arm after warmup in ABBA order.

| JPEG | TP4 | TP8 |
| --- | ---: | ---: |
| 574 × 424 | 17.53 → 16.90 | 17.05 → 16.57 |
| 2400 × 1700 | 78.44 → 77.64 | 55.89 → 55.15 |

All 12 exchange cases improved at both TP sizes in both runs. Median reduction in the final run was 3.65% at TP4 and 3.47% at TP8. TP2 and the small pair bypass this path. The TP4 pair rose 0.10 ms. All 39 cases matched exactly on each rank.

TP4 profiling on the smaller JPEG shows 68 generic transposes becoming four generic and 64 grouped copies. Median summed device time across three windows fell from 1.364 to 0.733 ms. Attention calls stayed at 32.

### Fused residual update on Ascend 910C

With [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) installed, `SGLANG_NPU_VIT_FUSION=1` can now perform each residual update in one launch. The kernel rounds the sum to BF16 before computing the FP32 mean square. Ascend 950 and older four-operator wheels keep the native mean. No new flag is required.

**P50 in ms, before → after.** [Samples and verification script](https://github.com/AkiYangDev/sglang/tree/6e1296b39614beac8128bdd16b1309d1307ff261/residual-norm). Compare `f18b40b9d3` to `497c17a173` with the same kernels (`7345c852`) and 266 vision tensors in both arms. CANN 9.3.0.P250 B221, BF16 fused blocks, NPU preprocessing, one request per group, no embedding hits. The timer covers in-memory JPEG bytes through synchronized embeddings. ABBA order after warmup. TP1 ran eagerly with 28 samples per arm in the table. TP2/4/8 used two graph slots and 14 samples per arm on rank 0.

| Input | TP1 | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: | ---: |
| 574 × 424 | 22.28 → 20.61 | 22.20 → 20.46 | 19.01 → 17.41 | 18.09 → 17.14 |
| Cat + dog | 41.03 → 38.79 | 23.20 → 21.48 | 23.51 → 21.69 | 23.29 → 21.63 |
| 2400 × 1700 | 207.42 → 203.25 | 124.48 → 122.24 | 80.33 → 78.21 | 57.67 → 55.95 |

**TP4 trace.** For 574 × 424, 64 residual updates went from 192 launches to 64. The initial mean remains. Median summed normalization task time including that mean fell from 1.952 to 0.558 ms across three windows per arm. Both traces have 32 attention calls. The table uses separate unprofiled samples.

**Correctness.** Ten TP1 inputs matched the native tower. The two fused paths matched exactly on each rank for 13 inputs each at TP2/4/8. Device tests passed with both the previous operator set (10 tests) and the updated set (16 tests), skipping one 950-only case in each run. These measurements exclude the HTTP server and language model.

### Repeated small images on Ascend 910C

With **fusion and graph caching enabled**, TP4 and TP8 can replay a single 1,521–3,071 patch grid by head. Warmups stay local. Only the MLP up projection uses grouped matmul. Keeping the QKV, output and down projections at full height preserves BF16 rounding.

**Rank 0 P50 in ms, before → after (reduction).** `2bbc88d2d1` → `f18b40b9d3`, CANN 9.3.0.P250 B221, JPEG bytes to synchronized embeddings, no embedding hits. Both arms used NPU preprocessing, two graph slots, one request per group and ABBA order after warmup. 20 calls per arm on TP4, 10 on TP2/8. TP2 stays local.

| JPEG inputs | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| 574 × 424 | 22.32 → 22.41 (-0.4%) | 22.46 → 19.47 (13.3%) | 22.74 → 18.70 (17.7%) |
| 224 × 224 | 22.24 → 22.18 (0.3%) | 22.39 → 18.85 (15.8%) | 22.47 → 17.32 (22.9%) |
| 896 × 448 | 27.64 → 27.46 (0.6%) | 27.47 → 21.53 (21.6%) | 27.46 → 19.35 (29.5%) |
| 700 × 630 | 31.47 → 31.57 (-0.3%) | 31.66 → 23.33 (26.3%) | 31.71 → 21.48 (32.3%) |

A 47 × 64 patch grid (896 × 658 pixels, six calls per arm) fell from 43.88 to 25.32 ms on TP8. On TP4 the 574 × 424 trace shows 32 attention calls in both arms, totaling 6.46 → 2.35 ms.

**Capture cost.** The first TP8 capture request for 574 × 424 rose from 62 to 238 ms with rotary and HCCL warmed. Include this cost for short sequences. The TP4 profile with prepared inputs measured 21.17 → 17.67 ms. All 13 cases matched at zero tolerance on every rank for each TP size. [Cold starts, samples, precision checks and operator timings](https://github.com/AkiYangDev/sglang/tree/c4e6c17a2acd648f96e2793ec39706fa9035d875/small-head-graphs).
