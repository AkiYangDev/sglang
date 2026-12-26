# Native multi-image encoding on Ascend 910C

A single large image can hold up the entire group when each rank owns a different image. The new schedule shares that grid across attention ranks. Smaller images can run on a separate stream. TP4 and TP8 can also process two large grids in sequence. TP2 keeps comparable pairs whole.

## Measurement

DeepSeek-V4.1-Flash-1214 vision weights, native BF16, CANN 9.3.0 B116. The two revisions share SGLang main `9d8a164d88e85f2a8052e956be6fa121bbd9713f`. The harness loads the previous PR implementation (`debd26ac191495249b674cd5b1fabfff0910023d`) and the candidate (`1e38fde694da7ecdac5e895098f44c463328ecc9`) in one process per rank, using the same weights and JPEG bytes.

Each call runs the image processor and distributed encoder directly with NPU preprocessing, preprocessing cache disabled and all images treated as misses. No graph replay, optional fused blocks, HTTP or language model. One request per group at a time. The start barrier is outside the timer. The timer ends after NPU synchronization. Rank 0 is the reporting rank. The other ranks are in [samples.csv](samples.csv).

Eight warmup calls per case, then ABBA interleaving. The five large multi-image cases use 20 measured calls per arm on TP4 and 10 on TP2 and TP8. The two medium controls use 12 per arm. Other cases use six. Each output was checked once against the previous revision at zero tolerance on every rank before timing. In three cases (triple, bigpair and mix), rank 0 then omitted its first image while peers kept all images. Each rank returned its own expected outputs.

## P50 in milliseconds

Before → after (latency reduction). Negative percentages indicate higher latency. The grids in [rank0.csv](rank0.csv) are in input order, height × width in patches. Medians of preparation and encoding are independent. Do not add them to reconstruct total latency.

| JPEG inputs | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| bigpair | 225.94 → 226.01 (0.0%) | 227.09 → 133.50 (41.2%) | 225.60 → 114.66 (49.2%) |
| bigsmall | 225.40 → 152.54 (32.3%) | 226.12 → 109.37 (51.6%) | 225.90 → 90.43 (60.0%) |
| dominant | 226.00 → 193.49 (14.4%) | 226.52 → 148.98 (34.2%) | 225.88 → 133.10 (41.1%) |
| edge | 93.70 → 93.77 (-0.1%) | 93.46 → 92.97 (0.5%) | 92.91 → 92.56 (0.4%) |
| medmix | 142.48 → 142.54 (0.0%) | 110.90 → 110.69 (0.2%) | 112.07 → 112.61 (-0.5%) |
| medpair | 110.99 → 110.74 (0.2%) | 110.51 → 97.95 (11.4%) | 111.44 → 100.25 (10.0%) |
| midtriple | 124.29 → 99.38 (20.0%) | 125.33 → 85.42 (31.8%) | 124.66 → 84.70 (32.1%) |
| mix | 231.06 → 234.97 (-1.7%) | 227.60 → 178.08 (21.8%) | 227.55 → 175.50 (22.9%) |
| near | 97.23 → 97.48 (-0.3%) | 97.23 → 97.45 (-0.2%) | 96.29 → 96.56 (-0.3%) |
| pair | 35.68 → 35.74 (-0.2%) | 36.12 → 35.91 (0.6%) | 29.42 → 29.48 (-0.2%) |
| single | 134.33 → 134.10 (0.2%) | 87.63 → 87.93 (-0.3%) | 68.47 → 68.19 (0.4%) |
| squarepair | 114.27 → 114.27 (0.0%) | 114.50 → 97.61 (14.7%) | 114.67 → 99.85 (12.9%) |
| triple | 226.23 → 153.06 (32.3%) | 227.11 → 111.72 (50.8%) | 227.36 → 94.12 (58.6%) |
| widepair | 226.47 → 226.76 (-0.1%) | 225.84 → 159.72 (29.3%) | 227.13 → 122.74 (46.0%) |

## Why keep some images whole?

In a [pilot](threshold-control.csv), TP8 split two medium grids (64 × 88 and 88 × 64) while encoding a third small image on the other stream. P50 rose from 111.57 to 131.58 ms. That layout needs two sequential passes with collectives. The revised schedule requires at least 7,800 patches in the largest grid for that overlap. A pair with no companion can still use the lower threshold.

## Separate profiler run

TP4 rank 0, triple, prepared inputs. [Operator counts and durations](operators.csv) come from three synchronized MindStudio regions per arm. The median region duration was 215.54 → 97.84 ms. Before (`native_0_*`), rank 0 owned the large grid. After (`native_1_*`), rank 0 shares that grid and also works on a small image. FIA calls rose from 32 to 64, while median summed FIA duration fell from 140.15 to 46.11 ms. The workloads on one rank therefore differ. The wall time is repeated for each operator in a marker. Task durations are sums by operator type for tasks starting in that window and can overlap across streams.
