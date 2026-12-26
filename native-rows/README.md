# Native large-image encoding on Ascend 910C

[PR #59860](https://github.com/sgl-project/sglang/pull/59860) with DeepSeek-V4.1-Flash-1214 BF16 vision weights and CANN 9.3.0 B116. The devices were idle before reservation. Other devices on the host were in use. Both revisions ran in the same process on the same SGLang base (`eb5e1dfe32`). Block fusion and graph capture were disabled.

Each rank previously computed the projections and MLP for the entire image. On grids with at least 4,900 patches the candidate computes QKV and the MLP for local rows and exchanges K/V for full attention. Each output projection still uses the original row count to preserve BF16 rounding.

## JPEG bytes to synchronized image embeddings

Rank 0 P50 in ms. The control already splits attention queries across ranks. Both arms include host processing, NPU preparation, communication, ViT, alignment and span assembly. No language model or HTTP server participates.

| TP | JPEG | Query split (`cc9063a0a1`) | Local rows (`debd26ac19`) | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 2 | 2400 × 1700 | 163.46 | 133.91 | 18.1% |
| 2 | 1792 × 896 | 138.21 | 112.47 | 18.6% |
| 4 | 2400 × 1700 | 128.71 | 87.09 | 32.3% |
| 4 | 1792 × 896 | 155.72 | 125.45 | 19.4% |
| 8 | 2400 × 1700 | 113.73 | 68.15 | 40.1% |
| 8 | 1792 × 896 | 94.94 | 67.43 | 29.0% |

**Run variability.** The TP4 wide case had substantial variation across runs. A previous test before removing a redundant eligibility scan on smaller grids measured 107.60 → 71.71 ms ([prior TP4 observations](prior-tp4.csv)). The table uses the last run of the complete matrix. The host was shared and these are paired comparisons within the same TP configuration.

## Reproduction and evidence

- Use one attention TP group. The harness loads the two native towers with the same state dict, calls `process_mm_data_async` with NPU preprocessing and a zero preprocessing cache budget, then calls `encode_images_parallel` and `encode_image_spans`. A separate CPU barrier precedes each timed request. All ranks process the same JPEG. The intermediate timer after preparation does not enforce device synchronization.
- [All rank-local observations](samples.csv) alternate the old and new paths in ABBA order. Two warmup rounds precede measurement. TP4 uses 20 timed calls per arm for large and wide, TP2 and TP8 use 12. The 48 × 64 and 64 × 64 grids use 20 calls per arm. The remaining controls use six per arm. Ranks from the same iteration are correlated.
- [Rank 0 results](rank0.csv) include the smaller controls and the threshold grid. All ten cases per topology were compared on every rank against the prior path at zero tolerance before timing. The harness also tested rank 0 having no local miss while the other ranks encoded the large image. The whole-image fallback matched the reference.
- [Profiler records](operators.csv) cover three additional TP4 rank 0 regions per arm on the large JPEG, starting with prepared image items. `native_0` is the control and `native_1` the candidate. Counts use compute tasks starting in the region. MatMulV3 plus GroupedMatmul fell from 32.80 to 11.03 ms by median summed duration. The sum of operator durations does not account for overlap.
- Sizes in pixels are large 2400 × 1700, wide 1792 × 896, square 1050 × 1050, edge 896 × 672, exact 1232 × 896, small 574 × 424, unaligned 1358 × 1036, other 1333 × 1045, mid 896 × 896 and limit 980 × 980.
