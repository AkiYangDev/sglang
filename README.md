# DeepSeek V4.1 vision on Ascend 950DT

This comparison isolates how attention TP ranks assemble unequal query shards. The original path repeats the local rows for every peer and calls AllToAll. The candidate reads each local shard directly with `all_gather_into_tensor_uneven` when the encoder plans a sharded graph. Both paths use the same BF16 blocks and replay settings. Default eager execution on 950DT is unchanged.

## Recompute the tables

```bash
python3 report.py
```

Only the Python standard library is required. Each JSON file contains the original per-rank millisecond samples (`times`) and graph counts after each call (`states`, local then sharded). The tables use rank 0. Timing starts after a process barrier and a device synchronization, and ends after span assembly and a second device synchronization. Each process checks every returned span against its own one-image eager reference outside the timing window, with zero relative and absolute tolerance.

| File | What varies | How to read it |
| --- | --- | --- |
| `samples.json` | The collective in one running process per TP size | `check2`, `check4` and `check8` correspond to attention TP2, TP4 and TP8. Four blocks run in A, B, B, A order per input. Each block starts with empty graph caches and runs 16 times. Pool calls 7–16 across the two blocks for each arm. The last four columns show each block's own median. |
| `fresh.json` | Separate workers running the previous commit (`oldg`) and the candidate (`live`) | The pair goes first, followed by the aligned grid, the uneven grid, the transposed grid and the mixed triple. A single launch per revision and size illustrates first use and capture costs. On 950DT, the new path uses uneven AllGather during warmup as well as replay for eligible grids. |
| `first.json` | An additional TP8 diagnostic with the large grid first | `oldcold8` used the previous commit. `newcold8` used the exploratory implementation that enabled native gathering for all sharded grids. These two single-grid plans use the same collectives as the final change. The pair runs last. This file is exploratory and separate from the final measurements. |

The pair has grids of 46 × 34 and 34 × 46 patches. The aligned and uneven grids measure 80 × 100 and 85 × 93. The triple puts the 80 × 100 grid between 34 × 46 and 46 × 34. At TP2 the triple distributes whole images, providing a control. At TP4 and TP8 its large grid is sharded.

## Run on hardware

Use one Ascend 950DT host with CANN 9.3.0.P250 (B221), a compatible torch_npu wheel exposing uneven AllGather, [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) at `fed157c291`, and an installed SGLang checkout. Set `VISION_MODEL` to a local DeepSeek-V4.1-Flash-1214 directory with its config, index and checkpoint shards. Run from a writable directory containing these scripts. The harness uses devices 0 through TP−1, Gloo for plans and HCCL for device operations.

```bash
export VISION_MODEL=/path/to/DeepSeek-V4.1-Flash-1214
# With SGLang e9c0657c59
for tp in 2 4 8; do bash run.sh replay "$tp" abba; done
# Run separately with 6266398bd1 and e9c0657c59
for tp in 4 8; do bash run.sh replay "$tp" fresh; done
```

Each rank prints `PASS replay <TP> <rank>` after all comparisons. The ABBA harness disables only the native gather for A and restores the actual selector for B. Fresh runs use the unmodified selector. The latter also cover different cache miss orders, a rank with no misses, a transposed grid, single-rank eviction, recapture and cache clearing. The earlier fresh harness used different run labels.

The model loads 266 checkpoint tensors. Inputs are resident BF16 patches generated with seed 1214. Fusion is on and graph capacity is six. CANN runs with strict HCCL determinism and AIV expansion. Results exclude file decoding, preprocessing, IPC, HTTP, text prefill and decoding. Timing a few fresh workers cannot establish a latency distribution for startup.

## Isolate reuse of the first normalized grid

The previous section changes only the collective. A separate experiment fixes the collective choice and alternates the projection code. Use the candidate checkout, set VISION_MODEL as above and place the previous implementation alongside the harness.

```bash
git -C /path/to/sglang fetch https://github.com/AkiYangDev/sglang.git b2e9d8ebb5c46c9b4d23f90604dceaae23007980
git -C /path/to/sglang show b2e9d8ebb5:python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py > original_blocks.py
for tp in 4 8; do
    bash ab.sh ef "$tp"
    bash ab.sh threeb "$tp"
done
```

Here `ef` runs fused blocks without graphs and `threeb` enables replay. In `workspace.json`, `ab4` and `ab8` are eager runs, while `abr4` and `abr8` use replay. A loads `original_blocks.py` from the [previous revision](https://github.com/sgl-project/sglang/blob/b2e9d8ebb5c46c9b4d23f90604dceaae23007980/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py). B runs the current implementation. Each arm uses two blocks of 16 calls. The report shows synchronized P50 as above, the total allocator requests over all 32 calls and the maximum allocated device memory across the two blocks on rank 0. Allocator requests include cached allocations. Reusing an output avoids a request even when the allocator could have supplied a cached block.

After timing, the eager harness checks an 80 × 100 grid. It inspects all 32 gather destinations on each rank. The first block already has all rows. Blocks 2–32 use one shared destination and the last gather returns an independent embedding. The audit runs outside the timing window.

The short TP8 eager test had variable 85 × 93 times. For a longer check, we changed the four-block order in `ab.py` from `ABBA` to `BAABABBA` and increased each block to 32 calls. The final rows of `report.py` show this `reverse8` run separately. The first two medians pool calls 7–32 across four blocks per arm. The next eight medians follow run order.

In `paired.json`, a final eager check alternates implementations on every call in ABBA order for 27 cycles per input. Discard two warmup cycles. The last six report rows show rank 0 medians for each arm, the median of 50 adjacent B − A differences in milliseconds, the number of pairs with B faster, and total pairs. For this check the loop in `ab.py` uses `"ABBA" * 27` with one call per implementation switch. No graph clearing or allocator measurements occur between paired calls.
