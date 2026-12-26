# DeepSeek V4.1 single-image vision latency at TP8

Ascend 910C, CANN 9.3.0.P253 B200, fused BF16 vision blocks, 128 synthetic text IDs split evenly around one image. One request at a time. The timer starts before processing in-memory image bytes and ends after assembling ordered vision embeddings and synchronizing the device. No reuse of image embeddings. No HTTP, tokenization, language model prefill or decode. These measurements do not establish TTFT or throughput.

## Reading the samples

Each arm ran 48 times per input. The order reverses on alternating iterations. Each arm has an independent graph cache per input. P50 and P95 in ms use calls 9–48. The mean includes all calls. Call 7 includes distributed capture on eligible grids with replay enabled. Report rank 0 separately from the other ranks, which observe the same requests. Check diff against the full, unsharded fused output on each rank.

| Dataset | Arm 0 (off) and 2 (one graph slot) | Arm 1 (off) and 3 (one graph slot) |
| --- | --- | --- |
| samples.csv, summary.csv | 3a44ee37d7e3646458780af1dc88d82f370a2c79 | 77b66a0d9dbc014a43ac2877a8b76cac2f1648c3 |
| candidate-samples.csv, candidate-summary.csv | 77b66a0d9dbc014a43ac2877a8b76cac2f1648c3 | Same commit with tp8.patch |

Arm 4 in samples.csv is an exploratory eager-only run at 2304–2703 patches. Use the separate candidate run to evaluate the patch. Compare within a run. The patch extends fused TP8 query sharding to 2304 patches in eager execution and graph warmup. The existing graph replay path stays in place.

| Key | Image | Grid |
| --- | --- | --- |
| cat | 574 × 424 JPEG | 34 × 46 |
| dog | 424 × 574 JPEG | 46 × 34 |
| png | 574 × 424 PNG | 34 × 46 |
| sm | 448 × 448 JPEG | 39 × 39 |
| r48 | 672 × 672 JPEG | 48 × 48 |
| med | 756 × 644 JPEG | 46 × 54 |
| odd | 714 × 714 JPEG | 51 × 51 |
| r52 | 728 × 728 JPEG | 52 × 52 |
| r47 | 658 × 658 JPEG | 47 × 47 |

## Verification

Extract tp8-single.zip and run `python verify.py` with a standard Python installation to check all recorded outputs and summary statistics. The 400 rows in sweep.csv compare attention and MLP up-projection on synthetic inputs at each newly eligible patch count. They complement the distributed image tests.

The device harnesses live58.py and live59.py require the corresponding SGLang checkout, matching Ascend runtime and fused kernels, weights and image fixtures. For live59.py apply `git apply tp8.patch` to the second commit. REFERENCE supplies the comparison commit's vision.py and vision_blocks.py as ref57.py and blocks57.py respectively. The raw timing data can be verified without these dependencies. No model weights, images or profiler traces are included.
