# DS1214 single-image prefill on Ascend 910C

[PR #59860](https://github.com/sgl-project/sglang/pull/59860) · [Analysis in Chinese](https://github.com/AkiYangDev/sglang/issues/49)

One request carries 128 synthetic text token IDs split equally around a single image. Start with encoded bytes and pretokenized text. Stop after the scheduler returns the ordered image span and the device synchronizes. The processor prepares the image, expands placeholders and sets item identity. Both implementations run through get_fixed_image_spans with the parallel encoder callback, without preprocessing or embedding cache hits. The reference is the unsharded fused image encoder. There is no HTTP, IPC, language-model forward, text embedding write or decoding.

The baseline uses [the preceding implementation](https://github.com/sgl-project/sglang/commit/3a44ee37d7e3646458780af1dc88d82f370a2c79). The candidate uses [the new implementation](https://github.com/sgl-project/sglang/commit/77b66a0d9dbc014a43ac2877a8b76cac2f1648c3). Both run over [the same main tree](https://github.com/sgl-project/sglang/commit/c7cb00f0f8c7ac79bc0455caef803d4bb15dd286) with 266 vision tensors, CANN 9.3.0.P253 B200, BF16 vision fusion and the same optional kernels. A process per rank uses an HCCL device group and a Gloo control group. Both implementations use the same loaded weights. Only the distribution planner and fused block implementation switch. No profiler is active. The four arms are interleaved, reversing order every iteration. Each has its own graph cache. The first image for each case also provides an untimed unsharded reference. Rank barriers, output comparisons and the reference run are outside latency timing.

## Rank 0 latency

Each row compares like-for-like operation. The graph column sets the capacity to zero or one. With a slot, the old TP2 implementation can use a local graph and the new one can capture a distributed graph. A zero in the shard_graph column does not rule out a local graph. P50 and P95 use calls 9–48. The mean includes all 48 calls, including graph recording. A negative change means lower latency. Check samples.csv for each individual rank and summary.csv for tail latency. Counts across ranks refer to observations of the same requests.

| TP | Image | Patch grid | Graph | Old P50 (ms) | New P50 (ms) | Change | Old mean (ms) | New mean (ms) | Change |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 574 × 424 JPEG | 34 × 46 | on | 19.86 | 16.64 | -16.2% | 20.47 | 18.48 | -9.7% |
| 2 | 424 × 574 JPEG | 46 × 34 | on | 19.96 | 16.72 | -16.2% | 20.44 | 18.12 | -11.4% |
| 2 | 574 × 424 PNG | 34 × 46 | on | 21.50 | 18.27 | -15.0% | 21.96 | 19.62 | -10.7% |
| 2 | 448 × 448 JPEG | 39 × 39 | on | 20.58 | 16.85 | -18.1% | 21.08 | 18.28 | -13.2% |
| 2 | 672 × 672 JPEG | 48 × 48 | on | 27.91 | 21.95 | -21.4% | 28.46 | 23.27 | -18.2% |
| 2 | 756 × 644 JPEG | 46 × 54 | on | 32.85 | 24.76 | -24.6% | 33.42 | 25.74 | -23.0% |
| 2 | 714 × 714 JPEG | 51 × 51 | on | 33.63 | 25.96 | -22.8% | 34.22 | 26.92 | -21.3% |
| 2 | 574 × 424 JPEG | 34 × 46 | off | 20.13 | 20.28 | +0.8% | 20.19 | 20.31 | +0.6% |
| 2 | 672 × 672 JPEG | 48 × 48 | off | 28.39 | 24.33 | -14.3% | 28.41 | 24.69 | -13.1% |
| 2 | 756 × 644 JPEG | 46 × 54 | off | 33.13 | 25.36 | -23.4% | 33.16 | 25.48 | -23.2% |
| 4 | 574 × 424 JPEG | 34 × 46 | off | 20.31 | 20.29 | -0.1% | 20.35 | 20.31 | -0.2% |
| 4 | 672 × 672 JPEG | 48 × 48 | off | 28.29 | 24.67 | -12.8% | 28.30 | 25.03 | -11.5% |
| 4 | 756 × 644 JPEG | 46 × 54 | off | 32.79 | 25.43 | -22.4% | 32.82 | 25.50 | -22.3% |
| 4 | 574 × 424 JPEG | 34 × 46 | on | 15.22 | 15.17 | -0.3% | 18.70 | 17.37 | -7.1% |
| 4 | 424 × 574 JPEG | 46 × 34 | on | 15.19 | 15.20 | +0.1% | 17.38 | 17.18 | -1.2% |
| 4 | 574 × 424 PNG | 34 × 46 | on | 16.78 | 16.72 | -0.3% | 18.83 | 18.79 | -0.2% |
| 4 | 448 × 448 JPEG | 39 × 39 | on | 15.53 | 15.55 | +0.1% | 17.67 | 17.56 | -0.6% |
| 4 | 672 × 672 JPEG | 48 × 48 | on | 18.74 | 18.70 | -0.2% | 21.48 | 20.85 | -2.9% |
| 4 | 756 × 644 JPEG | 46 × 54 | on | 20.82 | 20.87 | +0.2% | 23.83 | 22.78 | -4.4% |
| 4 | 714 × 714 JPEG | 51 × 51 | on | 22.01 | 22.00 | -0.0% | 25.02 | 23.76 | -5.0% |

On TP2 the first distributed capture for the cat took 78.01 ms on call seven. It takes reuse to repay capture overhead. For a 34 × 46 grid, TP2 with graphs off stays local and was slightly slower. TP4 already used head-parallel replay. The gain there is in eager execution on 48 × 48 and 46 × 54 grids. This experiment does not imply a TP1 speedup.

## Verify

Run `python verify.py` in this directory to recompute the summary. All 5,760 rank observations matched the unsharded output exactly. The separate synthetic sweep checks query splits and the local MLP up projection for each newly eligible patch count. It runs one image block's projections with random inputs on one device and does not exercise HCCL. The 24 merge orders are a separate integration check.

To repeat the device experiment, provision the tuned SGLang build and the checkpoint, tokenizer, Rust image extension, matching #1291 vision kernels and fixtures. Set WEIGHTS, IMAGES, RESULTS and REFERENCE to their respective directories. The reference directory must contain vision.py and vision_blocks.py from the preceding implementation renamed ref57.py and blocks57.py. Use a unique TAG for each test. The harness assumes one logical device per process, OMP_NUM_THREADS=2, TASK_QUEUE_ENABLE=1, HCCL_SOCKET_IFNAME=lo and GLOO_SOCKET_IFNAME=lo. Adapt the CPU affinity to the machine. The harness mounts no credentials and the files exclude model weights and images.

```sh
MODE=pr TAG=live257 python -m torch.distributed.run --nproc-per-node=2 live57.py
MODE=pr TAG=live457 python -m torch.distributed.run --nproc-per-node=4 live57.py
MODE=pr TAG=sweep57 python sweep57.py
```

The included scripts parameterize file paths and are formatted for readability. Inputs include JPEGs with the sizes in the table and a PNG of the cat. The small square and medium grids are resized from the large JPEG before timing. The processor maps a 448 × 448 image to the minimum square grid.
