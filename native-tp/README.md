# Native BF16 attention for one large image

[PR #59860](https://github.com/sgl-project/sglang/pull/59860) at `cc9063a0a1`, on main `eb5e1dfe32`. These tests isolate the cost of splitting query rows within a single attention TP group. They do not run the language model.

| Dataset | How to read it |
| --- | --- |
| [rank0.csv](rank0.csv) | P50 in ms and sample counts for each configuration. A positive reduction means less time. |
| [samples.csv](samples.csv) | Individual rank-local samples for all 3,456 timed observations. Ranks in the same iteration process the same request. |
| [windows.csv](windows.csv) | Rank 0 profiler regions for TP4 on the large JPEG. Each covers encoding from prepared items to synchronized embeddings. The last column sums the 32 FusedInferAttentionScore durations in ms. |

## What changed

With native blocks and a large cache miss, each rank has full K/V and computes only its assigned query rows. One gather per block restores all context rows in sequence order before the output projection. Every projection retains its original shape. The control forces the query layout to be empty, which retains whole-image execution in the same build. The candidate uses the normal planner, including the early return for small spans.

## Measurement

- DeepSeek-V4.1-Flash-1214 BF16 vision tower and aligner, native blocks, NPU preprocessing, no graph capture or preprocessing cache. CANN 9.3.0 B116 on Ascend 910C and 9.3.0.P250 B221 on Ascend 950DT.
- One local JPEG request at a time. Each process calls `process_mm_data_async` and then `encode_images_parallel` with the NPU image span encoder. All ranks begin each iteration after synchronization and a CPU barrier. Total time ends at NPU synchronization. The intermediate timestamp after preparation has no device barrier.
- A zero-tolerance embedding check on every rank precedes each timed case. An additional large-image run leaves rank 0 with no misses and compares the other ranks with their local references. Timed iterations use matching misses. The control and candidate alternate in ABBA order after two warmup rounds. Profiled calls are separate.
- `real27` uses TP4 and 20 calls per arm for large and wide. `more27` runs TP8 followed by a TP2 subgroup and uses eight calls per arm for those images. `quota27` repeats TP8 on 950DT with 20 calls per arm and a larger CPU quota. The smaller checks have four or six calls per arm.
- JPEG dimensions in pixels are large 2400 × 1700, wide 1792 × 896, square 1050 × 1050, edge 896 × 672, exact 1232 × 896, small 574 × 424 and other 1333 × 1045.

## 950DT TP8 variability

With a 44 CPU quota, wide-image P50 rose from 129.35 to 169.54 ms even though encoding fell from 62.90 to 39.90 ms. Individual preparation times ranged from about 7 to 131 ms. Repeating both arms with a 112 CPU quota gave 69.82 to 47.91 ms, including 63.12 to 41.25 ms for encoding. The repeat recorded zero throttled periods. The original run had no throttling counter, so the cause of the variability remains unconfirmed. Both runs are included.
