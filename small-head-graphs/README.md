# Repeated small images on Ascend 910C

## When to use this path

This targets repeated grids with different image contents. It needs fused vision blocks, graph capacity, `--mm-enable-dp-encoder` and TP4 or TP8 with head exchange. Six agreed warmups run locally. Capture distributes the attention heads and MLP up projection. The QKV, attention output and down projections keep the original row count and offsets. No new switch. For a few calls per grid, factor in capture cost before enabling graphs.

## Measurement

DeepSeek-V4.1-Flash-1214 visual weights, Ascend 910C, CANN 9.3.0.P250 B221, torch-npu 2.15.0.dev20261120, BF16, task queue mode 1. Both revisions use NPU preprocessing, `SGLANG_NPU_VIT_FUSION=1` and `SGLANG_NPU_VIT_GRAPH_CAPACITY=2`. The harness compares PR `2bbc88d2d128df70c3c2b64f435d49c5e610137e` and `f18b40b9d341235f848c8e79b4846729b37c20ae` with common runtime sources on main `9d8a164d88`. It calls the processor and distributed vision encoder directly. No HTTP, text generation or image embedding cache hits.

Each group processes one request at a time. The same JPEG inputs alternate between implementations in ABBA order. The timer starts after a barrier and ends after NPU synchronization. Graph caches are reset for each case except dog and odd, which reuse the cat graph with different contents or orientation. Each arm starts with a correctness check, then eight warmup calls including capture. Measured calls per arm are in [rank0.csv](rank0.csv). [Every rank](samples.csv) is available.

## Rank 0 P50 in ms

Previous → new (latency reduction). TP2, large images, the 3,072-patch boundary and multiple misses are controls. Negative numbers indicate slower measurements.

| JPEG inputs | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| almost | 43.50 → 43.56 (-0.1%) | 43.63 → 28.59 (34.5%) | 43.88 → 25.32 (42.3%) |
| cat | 22.32 → 22.41 (-0.4%) | 22.46 → 19.47 (13.3%) | 22.74 → 18.70 (17.7%) |
| dog | 22.29 → 22.53 (-1.1%) | 22.60 → 19.32 (14.5%) | 22.86 → 18.23 (20.3%) |
| edge | 30.88 → 30.97 (-0.3%) | 23.76 → 23.67 (0.4%) | 20.12 → 20.14 (-0.1%) |
| large | 125.54 → 125.60 (-0.1%) | 80.79 → 80.82 (0.0%) | 57.81 → 57.95 (-0.2%) |
| medium | 31.47 → 31.57 (-0.3%) | 31.66 → 23.33 (26.3%) | 31.71 → 21.48 (32.3%) |
| odd | 22.68 → 22.68 (0.0%) | 22.74 → 19.71 (13.4%) | 22.89 → 18.43 (19.5%) |
| pair | 23.49 → 23.46 (0.1%) | 23.68 → 23.58 (0.4%) | 23.44 → 23.28 (0.7%) |
| portrait | 28.77 → 28.81 (-0.1%) | 28.94 → 22.81 (21.2%) | 28.38 → 20.75 (26.9%) |
| square | 22.37 → 22.37 (0.0%) | 22.65 → 19.11 (15.7%) | 22.29 → 18.08 (18.9%) |
| tiny | 22.24 → 22.18 (0.3%) | 22.39 → 18.85 (15.8%) | 22.47 → 17.32 (22.9%) |
| triple | 138.22 → 138.31 (-0.1%) | 93.48 → 94.14 (-0.7%) | 71.74 → 71.53 (0.3%) |
| wide | 27.64 → 27.46 (0.6%) | 27.47 → 21.53 (21.6%) | 27.46 → 19.35 (29.5%) |

## Cold versus repeated grids

[Rank 0 warmup peaks](startup.csv) in ms for the first 574 × 424 image. These are separate runs, not additive costs. Each run had a correctness call before recording these samples. The last run is the source of the P50 table. All [per-rank warmups](warmup.csv) in that run are separate from replay.

| Group | New, no explicit warmup | New, rotary warmed | New, rotary + HCCL warmed | Previous, rotary + HCCL warmed |
| --- | ---: | ---: | ---: | ---: |
| TP4 | 496.34 | 503.69 | 152.86 | 53.54 |
| TP8 | 1982.45 | 1097.65 | 238.41 | 61.52 |

The first pilot starts without the server's head rotary warmup. The second run uses `warmup_vision_padding` with the attention-group configuration. In the third run the harness additionally performs one all-reduce on a scalar before measuring either variant. This last step isolates an initialized group. The PR does not add a startup collective. The capture request can still cost more than local replay.

## Accuracy and profiler

All 13 cases matched the previous head at zero tolerance on every rank at each TP size before and after timing. A missing image on rank 0 was tested separately. After clearing only rank 0's graph cache on TP4 and TP8, ten more calls per group matched the reference.

A separate sweep used the first block's real MLP up weight and a fixed random BF16 input. Every full matrix height from 1,521 to 3,071 and all 594 distinct local heights used by TP4 and TP8 matched the grouped result exactly. In contrast, substituting grouped matmul for the other two projections changed the outputs on small grids.

[MindStudio operator windows](operators.csv), prepared cat image on TP4 rank 0, three synchronized calls per arm. The median region was 21.17 → 17.67 ms. Summed FIA task duration was 6.46 → 2.35 ms. Each task is assigned to its start region. Count wall time only once per region.
