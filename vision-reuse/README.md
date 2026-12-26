# Ascend 910C vision regression and graph capture

[SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) at `d6f29bfc232644d538750244a64f0f17877b331a` compared with `370865e9484d99e3a4f0dda49446a06f152d0013`. The same 266 DeepSeek V4.1 Flash vision tensors and [#1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) operators were used throughout. CANN 9.3.0.P253 B200, PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120, TP4 with fused vision blocks. One request at a time, no text generation.

The shared ViT uses the original rotary path. The Ascend tower still batches Q/K rotations for small grids. For head-parallel graphs we allocate the send, receive and layout views once per forward. The block loop delegates the context write to its chosen attention layout.

## Capture requests

[Capture samples](capture.csv) start with prepared image features. A fresh one-slot graph cache per trial forces admission and capture again. For each patch grid we alternated old and new using ABBA order across 20 trials, dropping the first four. Each trial has six warmups, the call that creates and runs the graph, and a replay. The medians below measure synchronized rank-zero latency in ms over eight trials per version. The capture column includes the forward pass. It does not isolate graph construction time.

| Grid | Earlier capture | New capture | Earlier replay | New replay |
| --- | ---: | ---: | ---: | ---: |
| 39 × 39 | 79.35 | 78.04 | 14.47 | 14.54 |
| 52 × 52 | 85.41 | 83.93 | 17.49 | 17.43 |
| 55 × 55 | 88.94 | 87.84 | 18.87 | 18.94 |
| 48 × 63 | 88.20 | 87.05 | 18.70 | 18.68 |

## JPEG to complete embeddings

[Request samples](requests.csv) include the image processor, ViT, aligner, span assembly and synchronization. Each single image uses the same photograph resized to the target grid and encoded at JPEG quality 91. The mixed request contains three images. Graph capacity is zero or four. After the first 16 calls in ABBA order we kept 20 calls per version per case. The largest absolute change in median latency across nine cases was under 0.6%. This run shows stable steady-state performance.

The processor outputs matched on feature values and grid dimensions. All 2,016 request and 2,560 capture-experiment rank outputs passed torch.equal against the previous eager path, including warmups. The counts include all four ranks. Arm 0 denotes the previous version and arm 1 the candidate. Run `python verify.py` to check recorded equality flags and recompute medians.
