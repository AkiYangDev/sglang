# Reusing a vision capture stream and replacing cold graphs on Ascend 910C

[SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) · [Code tested](https://github.com/sgl-project/sglang/commit/e0e640cddb2533971ed061f35b6640020aa7e4a8) · [Companion operators](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)

## When does earlier replacement help?

A new image grid kept arriving while all four graph slots were occupied. One incumbent had been idle for more than 128 sharded calls. Previously a new grid needed 128 eligible uses of its own before it could take that slot. For a small grid that shards only with native head exchange, the candidate now requires 32 prior uses. Both policies keep the 128-call idle check, process group and stream restrictions, and the existing agreement between ranks. Admission into a free slot still takes six warmups on this device. Capture remains opt-in.

Times below are rank 0 wall time in ms, measured from in-memory JPEG bytes through synchronized image embeddings. The two rounds ran in opposite policy order. Each arm includes the initial captures. The 96-request phase is part of the 268-request sequence.

| TP | Window per round | Previous mean | New mean | Previous P50 | New P50 | Previous P95 | New P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | All 268 | 20.65 | 19.82 | 19.41 | 18.48 | 27.31 | 27.39 |
| 4 | New grid × 96 | 20.79 | 17.97 | 20.76 | 15.28 | 21.00 | 21.02 |
| 8 | All 268 | 20.06 | 19.15 | 17.91 | 17.03 | 27.43 | 27.63 |
| 8 | New grid × 96 | 20.94 | 17.68 | 20.91 | 14.51 | 21.18 | 21.16 |

**Cost to the request that records a graph.** During the new-grid phase, maximum latency increased from 22.20 to 100.27 ms at TP4 and from 21.88 to 125.67 ms at TP8. Each round recorded one additional graph at index 196. The new policy reduced average cost over this sustained run. A run ending shortly after recording can lose time. P95 did not improve. For workloads sensitive to a single spike, keep capture disabled or warm the relevant grids before routing traffic.

The 32-use budget allows for two captures at roughly 70 ms each and a saving of about 5 ms per subsequent replay in the TP4 small-grid probe. A separate experiment also lowered the incumbent's idle period to 32. That version recorded twice more in the alternating-burst case and increased mean time from 22.74 to 24.22 ms. We kept the longer idle period.

## Why keep a single capture stream per device?

An isolated TP4 stress test ran four grids per cache, with six warmups, capture, then replay per grid. On the previous implementation, the 30th capture failed on all four workers with CANN 107025 at `capture_end`. The CANN message said a substream had not rejoined the origin. The PyTorch stream ID moved from 127 to 96 at the failure. This reproduced independently of the replacement experiment. The identifiers come from PyTorch. The test does not establish the identity of the other stream in the error.

The stream-reuse probe completed all 48 captures on one stream. The final code also passed a separate 48-capture run with 12 cache clears and 1,536 exact embedding comparisons across four ranks. Local and sharded captures use the same per-device stream, with waits on both sides. Each graph keeps its own input, output and rotary buffers. Replay keys still include the calling stream.

[Stream IDs and failure index](streams.csv) · [Final recapture timings](recapture.csv)

## Where the capture time went

Four TP4 rounds on the 34 × 46 grid, median ms on rank 0. Each round started with an empty graph cache. The initial probe used monotonic host timers around the graph context, block dispatch and the first replay call. These host intervals can overlap device work. The end-to-end measurement here used preprocessed inputs and synchronized the device after encoding.

| Request | Context entry | 32 blocks | Context exit | First replay call | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| First sharded capture | 8.25 | 50.51 | 1.86 | 9.92 | 85.49 |

With additional timing around each exchange, current `all_to_all_vc` took 87.93 ms for the whole first capture request. Equal row splits with the same API took 84.02 ms. Replacing it with `all_to_all_single` took 440.06 ms for equal splits and 442.53 ms for variable splits. The latter two had no useful replay gain. We retained the original collective and partitioning.

[Per-rank capture phases](phases.csv) records host timings. The communication column is inside the blocks interval. `base` uses the original splits and `even` balances rows with the original API. `equal` and `split` use the alternative API. These probes used [the previous implementation](https://github.com/sgl-project/sglang/commit/992f00b7bfe8412c8c63c29e294099f104efcf60). They are separate from the policy measurements.

## Reproduction

- DeepSeek-V4.1-Flash-1214 BF16 vision and alignment weights from the W4A8 release, CANN 9.3.0.P253 B200, PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. One worker per logical device with two OpenMP threads and two workers per NUMA node. Task queue mode 1, NPU image processing, fused blocks, graph capacity four. No HTTP, language model or embedding reuse.
- Run one request at a time through the image processor and `encode_images_parallel`. Use a CPU process-group barrier before each request, start timing before preprocessing and stop after device synchronization. Compare the output bytes on every rank with that rank's eager result after timing. Both arms share the stream fix to isolate the policy change.
- To fill the cache, cycle eight times through 32 × 64, 45 × 50, 53 × 39 and 40 × 40 patch grids in that order. For the `stale` case, cycle through the last three grids 44 more times. Then run 96 requests alternating cat, dog and odd, followed by eight returns of the first grid. These three JPEGs have 34 × 46 or 46 × 34 grids, so they share one graph and exercise orientation changes. The two arms start with a fresh cache each time.
- The `short` case replaces the 96 requests with 12. The `rotate` case follows the initial 32 calls with three bursts of 36 requests each, using the new grid, first grid and new grid in order. The `repeat` case starts empty and uses the new grid for 52 calls. None of these controls changed capture decisions. They ran once per arm.
- [requests.csv](requests.csv) includes both policies and every rank. The 21,888 checks count per-rank outputs, with 1,824 logical requests per topology across both policies. Run `python3 verify.py` to verify pairing, capture decisions and output checks and recompute the tables. P50 is the median and P95 uses nearest rank.
