### Single images with native graph caching on Ascend 910C

Previously, enabling the graph cache disabled native sharding even for images too large to capture. The encoder now keeps local replay for up to 3,072 patches and can split larger grids eagerly. Graphs remain opt-in. This change does not speed up the graph-off path.

**Rank 0 P50 in ms, before → after (reduction).** `1e38fde694` → `2bbc88d2d1` on main `9d8a164d88`, CANN 9.3.0.P250 B221. Both arms used `SGLANG_NPU_VIT_GRAPH_CAPACITY=2`, native BF16, NPU preprocessing and the attention groups used by `--mm-enable-dp-encoder`. JPEG bytes to synchronized embeddings, one request at a time, all embedding misses. ABBA order, 20 calls per arm on TP4 and 10 on TP2/8 except 896 × 896 (six per arm).

| JPEG inputs | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| 2400 × 1700 | 227.40 → 134.09 (41.0%) | 227.56 → 88.95 (60.9%) | 226.97 → 68.04 (70.0%) |
| 1792 × 896 | 194.35 → 113.62 (41.5%) | 194.92 → 73.31 (62.4%) | 194.53 → 55.81 (71.3%) |
| 896 × 896 | 70.47 → 57.45 (18.5%) | 71.07 → 51.04 (28.2%) | 71.09 → 48.53 (31.7%) |
| 574 × 424 | 28.09 → 28.03 (0.2%) | 27.90 → 27.92 (-0.1%) | 27.85 → 27.79 (0.2%) |
| Large + wide | 226.13 → 225.96 (0.1%) | 227.65 → 155.69 (31.6%) | 228.28 → 119.52 (47.6%) |

**Rounding check.** For 75 × 75 patches, projecting four local contexts independently changed 78 / 140 / 87 / 71 BF16 values in block 1. Keeping each slice in its original full grid matched exactly. Six native device tests and four subtests passed on 910C, including the new interior shard case. The 950DT graph change has CPU coverage only.

**TP4 profile, 2400 × 1700.** With prepared inputs, the median synchronized window fell from 216.73 to 76.98 ms across three regions per arm. The same 32 FIA calls took 140.29 → 37.69 ms in total. All 13 cases matched at zero tolerance on every rank at each TP size. The three multi-image cases also passed with different misses across ranks. [Samples, precision checks and operator timings](https://github.com/AkiYangDev/sglang/tree/508dfa6c4cca6b1ad4c8874dc2e1a97d12567322/native-graph-lim### Native multi-image scheduling on Ascend 910C

[Per-rank samples, controls and profiler windows](https://github.com/AkiYangDev/sglang/tree/d0c24801ad149684c09dcca27baf0d587453311f/native-multi) compare `debd26ac19` → `1e38fde694` on CANN 9.3.0 B116, native BF16, fusion and graphs off. Rank 0 P50 in ms from JPEG bytes to synchronized embeddings.

| Inputs | TP4 | TP8 |
| --- | ---: | ---: |
| Large + small | 226.12 → 109.37 | 225.90 → 90.43 |
| Small + large + small | 227.11 → 111.72 | 227.36 → 94.12 |
| Large + wide | 225.84 → 159.72 | 227.13 → 122.74 |

TP2 kept large pairs whole. Large + small + wide was 1.7% slower there. A pilot split two medium grids alongside a small image and increased TP8 latency from 111.57 to 131.58 ms, so this case keeps whole images. All 14 cases matched at zero tolerance on each rank.


### Earlier single-image sharding on Ascend 910C

[Projection sharding, `cc9063a0a1` → `debd26ac19`](https://github.com/AkiYangDev/sglang/tree/89d499ccd802aba71cd57574ac05a2ccf1a569e2/native-rows). With graphs off on CANN 9.3.0 B116, splitting QKV and MLP rows lowered 2400 × 1700 JPEG-to-embedding P50 from 128.71 to 87.09 ms on TP4 and 113.73 to 68.15 ms on TP8. TP4 wide-image latency varied between runs on the shared host. The 96 grouped and 32 full-shape projections together took 11.03 ms vs 32.80 ms before (TP4 rank 0, summed task time). All ten cases matched at zero tolerance. At 64 × 64 patches the extra K/V exchange cost more than it saved on TP8. From 70 × 70 all three groups benefited.
