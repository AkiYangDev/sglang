# DS1214 image encoding on Ascend

Evidence for [sgl-project/sglang#59860](https://github.com/sgl-project/sglang/pull/59860). Tested `83f018ddc6` merged onto `eb5e1dfe32`. vLLM Ascend used the vision sources at `03ae2adf18` and vLLM shared vision sources at `0e94d321ca` on installed 0.34.0 environments.

## Bytes to synchronized image embeddings

P50 in milliseconds, one logical device, one request at a time. Eight warmups and 20 timed calls per case per configuration. Each configuration ran separately. Both SGLang builds used the same Rust extension. The device option sets `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1` and selects the generic tensor implementation on main and the Ascend implementation on this PR. No preprocessing cache, optional block fusion or graph capture. The benchmark excludes the language model.

| Device | Input | main | main + device | PR | PR + device | vLLM Ascend |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 910C | single | 51.70 | 49.16 | 27.78 | 29.48 | 36.93 |
| 910C | dog | 44.91 | 48.78 | 28.06 | 29.50 | 36.86 |
| 910C | png | 49.13 | 53.68 | 29.76 | 31.06 | 41.16 |
| 910C | odd | 51.22 | 48.70 | 28.13 | 29.74 | 37.07 |
| 910C | pair | 104.58 | 97.14 | 49.21 | 49.09 | 54.32 |
| 910C | triple | 155.17 | 142.85 | 70.14 | 69.73 | 86.53 |
| 910C | large | 268.85 | 266.26 | 231.37 | 225.06 | 280.03 |
| 910C | largepng | 335.45 | 330.69 | 253.42 | 248.87 | 344.63 |
| 910C | bigpair | 432.78 | 398.97 | 339.36 | 334.92 | 395.56 |
| 910C | mixed | 556.92 | 518.58 | 455.20 | 448.21 | 511.39 |
| 950DT | single | 61.21 | 57.94 | 25.48 | 20.52 | 35.66 |
| 950DT | dog | 62.57 | 63.23 | 25.55 | 20.61 | 35.76 |
| 950DT | png | 67.64 | 66.61 | 27.49 | 22.18 | 41.59 |
| 950DT | odd | 63.99 | 61.52 | 25.39 | 20.57 | 37.69 |
| 950DT | pair | 116.84 | 104.43 | 34.39 | 30.75 | 53.36 |
| 950DT | triple | 186.49 | 156.63 | 38.41 | 33.93 | 73.56 |
| 950DT | large | 140.61 | 127.98 | 98.95 | 91.08 | 173.05 |
| 950DT | largepng | 207.66 | 203.92 | 126.29 | 114.95 | 242.78 |
| 950DT | bigpair | 218.02 | 212.15 | 141.60 | 129.79 | 231.45 |
| 950DT | mixed | 307.21 | 297.76 | 188.84 | 174.64 | 287.80 |

The first four inputs are a 574 × 424 cat JPEG, 424 × 574 dog JPEG, 574 × 424 cat PNG and 573 × 424 cat JPEG. Pair and triple use cat/dog and cat/dog/cat. Large images are 2400 × 1700. The large pair adds a 1050 × 1050 JPEG. The mixed triple uses large/dog/1792 × 896.

## Files

- [samples.csv](samples.csv) contains unprofiled calls. Group by device, path and case. Use the median of total_ms. The other two times are the processor and the remaining synchronized call. Their medians need not sum to the median total. Differences are measured once per case against the main default. The recorded outputs include image delimiters.
- `main26` and `on26` are main with device preprocessing off and on. `off26` and `new26` are this PR with the same two settings. `asc26` is vLLM Ascend.
- [windows.csv](windows.csv) contains three separate profiled calls per case and engine. Join TASK and COMPUTE_TASK_INFO by globalTaskId and take the union of compute intervals clipped to each marker. The uncovered time includes work outside compute kernels. It does not measure CPU time.
- [operators.csv](operators.csv) sums per-operator kernel durations in each marker. This may count overlap more than once. Do not add operator medians to predict latency.
- The six MindStudio Insight screenshots show the three-image request markers. Read Duration(ns) in the Find panel. Zoom and sampling overhead differ.
