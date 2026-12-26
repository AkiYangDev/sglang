# Host submission delays on Ascend 910C

[PR 59860 at 992f00b7bf](https://github.com/sgl-project/sglang/commit/992f00b7bfe8412c8c63c29e294099f104efcf60) · [Vision operators](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90) · [Previous packed-projection measurements](https://github.com/AkiYangDev/sglang/tree/d04973dddbe7879ee2f8f70a9e290a5912921789/packed-rows)

## What happened in the slow request

MindStudio Insight found 72 consecutive three-image slices. In a controlled test, the submitting thread ran on one CPU for request 48 and moved to a core on another NUMA node before request 49. The ACL thread also changed nodes during request 49. Request 50 ran on the first CPU again. Every window had 824 compute tasks. The table reports ms.

| Metric | 48 | 49 | 50 |
| --- | ---: | ---: | ---: |
| Profiled window | 55.51 | 122.91 | 60.88 |
| Main-thread CPU time inside request | 43.49 | 117.07 | 55.63 |
| First through last CANN compute launch | 40.38 | 110.83 | 53.95 |
| Device compute union | 48.94 | 48.81 | 49.01 |
| Gaps between compute tasks | 2.52 | 62.01 | 5.10 |
| Fused attention | 17.58 | 17.45 | 17.65 |

The extra time accumulated across many gaps. The longest gap in request 49 was 1.12 ms. The main thread spent about 0.06 ms waiting on the run queue across the surrounding scheduler snapshots, and the final synchronization took 0.41 ms. CPU and NPU intervals overlap. Compute gaps can include other work, such as transfers.

[All 72 windows](timeline.csv) correspond to markers sched40_triple_0 through sched40_triple_71. Each Insight start and duration matched PYTORCH_API. The attribution joins TASK and COMPUTE_TASK_INFO to CANN_API by connection ID. Active time is the union of device compute intervals. Gaps are the span between first and last task less that union. The first 24 requests had unrestricted CPU placement. The next 24 alternated between two cores on one node. The final 24 alternated between nodes.

An independent [unprofiled crossover](crossover.csv) measured 48 triples per controlled condition. The maximum was 57.33 ms on a fixed core, 55.09 ms alternating within one node, and 95.24 ms alternating across two nodes. The cross-node outliers appeared during the first few transitions. This reproduces a mechanism capable of delaying host submission. It cannot identify the cause of every earlier untraced spike.

## Deployment check on the unchanged PR

We compared unrestricted placement with SGLang's existing numa_bind_to_node helper before loading vision weights. Both ran inside the same CPU quota. Restricting the workers to one node reduced the allowed CPU mask from 640 to 80 logical CPUs. This experiment changes both the width and locality of the CPU mask. It does not isolate CPU locality from other effects.

| Input | Default P50 | Bound P50 | Default P95 | Bound P95 | Default max | Bound max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Landscape JPEG | 22.90 | 20.31 | 26.82 | 20.76 | 27.70 | 21.28 |
| Portrait JPEG | 22.98 | 20.46 | 26.79 | 20.76 | 28.63 | 23.11 |
| Adjacent size | 22.58 | 20.52 | 27.47 | 21.03 | 29.65 | 22.52 |
| Two small images | 38.19 | 36.86 | 42.54 | 37.45 | 44.12 | 38.16 |
| Three small images | 54.45 | 52.93 | 56.95 | 53.62 | 65.34 | 54.72 |
| 2400 × 1700 JPEG | 201.45 | 200.42 | 204.18 | 201.81 | 205.56 | 201.93 |

All numbers are milliseconds from compressed bytes through synchronized visual embeddings. Each arm ran twice with 408 requests per process, in bound, default, default, bound order. Each process first warmed all six cases five times. Then each of 24 rounds shuffled the same 17 inputs with the same seed. Three small images account for 480 samples per arm. Each other case has 48 samples per arm except the small pair, which has 144. The six warmup output hashes matched the reference across runs. Timing includes per-request process counters at the boundaries but excludes the surrounding thread snapshots. The harness used TP1, one outstanding request, graph replay off, no cross-request embedding reuse, two PyTorch CPU threads, fused NPU vision and device preprocessing. The same device, CANN 9.3.0.P253 B200, PyTorch 2.15.0, torch_npu 2.15.0.dev20261120 and 266 vision tensors were used throughout.

Run `python verify.py` to check the [raw samples](placement.csv), case sequence, medians and nearest-rank P95. Use the node assigned to each worker on the target host when testing `--numa-node`. Verify the runtime thread CPU masks and compare with unbound workers on the same traffic. Only the binding helper and standalone encoder were exercised here. The full HTTP server and other hardware require separate validation.

## Changes left out

Pinned uploads shortened submission but raised pair P50 from 39.30 to 42.61 ms in a graph replay experiment. On the eager path, reusing projection views cut median triple submission from 27.47 to 24.03 ms, yet median latency was essentially unchanged (52.94 vs 52.99 ms) and peak allocated memory grew by about 41 MiB. The runtime defaults and projection code remain unchanged.
