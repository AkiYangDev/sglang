# Smaller native vision grids on Ascend 910C

[Previous PR revision](https://github.com/sgl-project/sglang/commit/1e0278092d4e2094bb17884303da3882ebc9e187) · [Updated revision](https://github.com/sgl-project/sglang/commit/95b69f7ac5cc5f60b37017557762bb2ef060b8bd)

## Where the numerical difference starts

Forcing a local grouped matmul at every grid size changes the output. To find the first divergence, we replayed the first vision block on actual processed image patches using TP2. Each stage received the reference inputs, so downstream comparisons exclude propagated errors. We also forced alternative projections in all 32 blocks and compared the final embedding against unsharded execution.

| Grid | Block 0 QKV differences | Block 0 MLP down differences | Both grouped, final differences | Restore QKV only | Restore down only | Restore both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 × 48 | 433 | 127 | 1,131,845 | 1,121,028 | 1,124,615 | 0 |
| 50 × 50 | 0 | 152 | 1,271,468 | 1,271,468 | 0 | 0 |
| 52 × 52 | 0 | 0 | 0 | 0 | 0 | 0 |

Counts are unequal BF16 elements. Block 0 counts combine disjoint local rows. Each rank returns the full embedding, so the last four columns report one rank. All runs kept the attention output projection at its original shape. Restoration used a zero-filled full grid with local rows in their original positions and the original linear operator.

* Repeating the original projection and zeroing other rows while preserving the full input shape both gave identical local rows. Changing from full to local **grouped** matmul also preserved all tested prefixes. Even at the full shape, changing the operator from linear to grouped matmul reproduced the differences on the affected inputs.
* With identical input tensors, both RMS normalizations, query rotation, gathered K and V, attention, the grouped MLP up projection and SiLU gating matched at all 14 tested grids. Replacing the attention output projection with a local linear operation separately changed 351 elements at 64 × 64. The updated code keeps the full projection.
* A separate BF16 projection scan compared full linear and local grouped results against a 4,900-row grouped reference. At blocks 0 and 16 over 2,000–3,072 rows, QKV differed up to 2,336 and MLP down up to 2,544. A second scan at blocks 0, 8, 16 and 24 over 3,072–3,600 rows had no differences. These boundaries describe this runtime and checkpoint. We did not infer the internal CANN reduction algorithm from the output.

[Block 0 measurements](block0.csv) · [Full tower ablations](ablation.csv) · [Projection scans](projection-scan.csv)

## Production policy

Reuse two existing execution paths. Query splitting retains the full linear operators. Splitting QKV and MLP rows saves more work once the larger grids amortize K/V communication. The planner and tower use the same row threshold.

| Attention TP | First query split | First local QKV and MLP |
| --- | ---: | ---: |
| 2 | 2,304 | 2,916 |
| 4 | 2,304 | 3,600 |
| 8 | 3,072 | 4,900 |

These are patch counts after resizing for a single native eager grid. Local graph eligibility and custom projection checks still apply. The TP8, fused block and Ascend 950 execution policies are unchanged.

## Timing method

DeepSeek V4.1 Flash 1214 BF16 vision weights and aligner, Ascend 910C, CANN 9.3.0.P253 B200, PyTorch 2.15.0, torch_npu 2.15.0.dev20261120. The distributed harness used NPU preprocessing and the parallel image encoder with HCCL and a Gloo control group, no graph capture, no fusion and no embedding reuse.

A single JPEG at a time was processed from bytes through synchronized embeddings with the same weights and both implementations loaded per worker. Each input was resized from one photo and encoded once at JPEG quality 91. Its resolution was 14 pixels per grid unit on each axis. Both arms received the same bytes. Device synchronization and a host barrier preceded each call. Comparisons ran outside the timer. These tests exclude HTTP, text prefill and decoding.

[Sample log](samples.csv) records rank, grid, arm (0 previous, 1 updated), iteration, elapsed ms and exact match. Each grid started with two warmups per arm, followed by 20 samples per arm for the changed grids and six for controls in ABBA order. P50 uses rank 0. Run `python verify.py` with the CSVs in this directory to reproduce the timings and validate the numerical comparisons.

## Results

All 3,784 rank outputs, including warmups and controls, matched with `torch.equal`. The 15 changed grids at TP2 improved by 3.7–20.7% and the ten at TP4 by 4.9–23.9%. The largest absolute median change on a control was 0.18 ms.

| Grid | TP2 P50 (ms) | Reduction | TP4 P50 (ms) | Reduction |
| --- | ---: | ---: | ---: | ---: |
| 48 × 48 | 35.92 → 33.38 | 7.1% | 36.12 → 34.36 | 4.9% |
| 50 × 50 | 41.40 → 36.22 | 12.5% | 41.34 → 34.25 | 17.1% |
| 52 × 52 | 43.93 → 38.34 | 12.7% | 43.59 → 35.37 | 18.9% |
| 55 × 55 | 51.91 → 41.43 | 20.2% | 51.94 → 39.63 | 23.7% |
| 48 × 63 | 51.90 → 41.14 | 20.7% | 51.73 → 39.35 | 23.9% |

[Separate device traces](profile.csv) for 55 × 55, rank 0. Each value is the median of three synchronized torch_npu Level 1 windows after preprocessing. Operator durations are sums of tasks per window and may overlap with communication. Use the unprofiled measurements above for latency.

| TP | Attention (ms) | QKV and MLP (ms) | Collective calls | Communication (ms) |
| --- | ---: | ---: | ---: | ---: |
| 2 | 21.46 → 11.61 | 10.84 → 5.98 | 0 → 65 | 0 → 8.48 |
| 4 | 21.49 → 6.17 | 10.98 → 11.01 | 0 → 32 | 0 → 2.80 |

TP4 splits only queries here. TP2 gathers K and V per layer and restores the final grid once. The difference illustrates why the projection threshold depends on group size.
