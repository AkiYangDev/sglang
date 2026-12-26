# Packing attention heads on Ascend 910C

Compare [SGLang 497c17a173](https://github.com/AkiYangDev/sglang/commit/497c17a173058cfca62766c84a35587d12700166) against the group transpose in [SGLang 776ab4df10](https://github.com/AkiYangDev/sglang/commit/776ab4df10ce8f327209d443a9635aa2c10d1086). Both arms used [sgl-kernel-npu 9634c2c7](https://github.com/AkiYangDev/sgl-kernel-npu/commit/9634c2c7c2d4a59b818a1ebbb8ea5ea60eaa60a1) from source. The previous blocks used native transposes. Only the candidate invoked the new kernel.

## How to read the data

Run `python verify.py` with Python 3. It recomputes [rank 0 P50s](rank0.csv) from [all rank samples](samples.csv), checks sample counts and verifies task counts in [the profiling windows](operators.csv). The runs are independent. Run 1 tested the layout change before adding startup warmup. Run 2 used the final code and tracked transpose launch specializations. Startup covered both directions at TP4 and TP8. No new specialization appeared during the measured grid sweep.

- CANN 9.3.0.P250 B221, PyTorch 2.15.0, torch_npu 2.15.0.dev20261120, 266 DeepSeek-V4.1-Flash-1214 vision tensors, BF16 fused blocks, NPU image preprocessing and two graph slots per rank.
- Each arm processed a single request at a time from in-memory image bytes to synchronized embeddings. No embedding hits, serving queue or text generation. After an initial correctness call and [eight warmup calls per arm](warmup.csv), alternate in ABBA order for 14 or six samples per arm per input. Synchronization and a group barrier preceded each timer. Report medians of total latency, not sums of per-stage medians.
- Compare the two arms on every rank at zero tolerance before and after timing. Also test asymmetric embedding misses and graph eviction on one rank. All comparisons passed. Input identifiers denote individual test fixtures. The grids column gives patch rows and columns in image order.
- TP4 and TP8 shard attention heads for 11 single images and the large image in the three-image request. TP2 and the two-small-image request bypass this exchange. Keep them as controls. The TP4 pair P50 rose by 0.25 and 0.10 ms in the two runs.

## Results

| Input | TP4 run 1 | TP4 run 2 | TP8 run 1 | TP8 run 2 |
| --- | ---: | ---: | ---: | ---: |
| 574 × 424 JPEG | 17.62 → 16.75 | 17.53 → 16.90 | 17.12 → 16.40 | 17.05 → 16.57 |
| 2400 × 1700 JPEG | 78.72 → 77.43 | 78.44 → 77.64 | 56.10 → 55.50 | 55.89 → 55.15 |
| Three images | 91.85 → 90.02 | 91.32 → 90.29 | 69.46 → 68.93 | 69.45 → 68.98 |

Values are before → after in ms. For each TP size, take the median of the 12 individual percentage reductions on the exchange path. This gives 4.18% and 3.65% for TP4, 3.76% and 3.47% for TP8.

## Device timeline

Separate TP4 rank 0 profiles used the 574 × 424 image with inputs already prepared. Each run has three synchronized windows per arm. The existing markers `native_0_*` and `native_1_*` refer to the previous and updated fused paths respectively. Assign compute tasks by start time. Per window, sum durations for Transpose and the new group transpose, then take the median. The counts changed from 68 generic transposes to four generic and 64 group transposes, with 32 attention calls throughout. Median task sums were 1.353 → 0.690 ms and 1.364 → 0.733 ms. Device task sums can overlap and are distinct from the image latency above.
