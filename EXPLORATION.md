# DeepSeek-V4.1 shared-memory handoff on Tesla T4

The earlier revision of [PR #60711](https://github.com/sgl-project/sglang/pull/60711) staged CPU tensors on Ascend. This experiment asks what would happen if a CUDA worker using the same local CPU transport also staged them.

**PR** is [713ae8080a](https://github.com/sgl-project/sglang/commit/713ae8080a70799d4451d9dfd55341d958195178). **Stage** is an isolated experiment. It changes only the processor's device check from `server_args.device == "npu"` to `server_args.device in ("npu", "cuda")`. All other eligibility checks stay in place. This exploratory change was never pushed. See the [final comparison](README.md) for the narrower CUDA gate. Both arms run CUDA copies on the same GPU in each trial.

The tables show **PR → Stage** in milliseconds. Columns A and B are separate Colab allocations. Each machine had a Tesla T4 with 15 GiB, PyTorch 2.14.1+cu130, two PyTorch CPU threads and no preprocessing cache. The media are the [two example JPEGs](https://github.com/sgl-project/sglang/tree/713ae8080a70799d4451d9dfd55341d958195178/examples/frontend_language/quick_start/images) and a 2400 × 1700 JPEG made by resizing the cat image before timing. All three means cat, dog and large JPEG in that order.

## Four concurrent requests across two processes

A tokenizer process prepares four requests concurrently and calls SGLang's `wrap_shm_features` and `sock_send`. A separate process uses `sock_recv` and `unwrap_shm_features` over local ZMQ, then copies the features to CUDA. Time starts before image processing and ends when the last device copy has synchronized. It includes one or more images per request. Each arm ran four warmup waves and 30 measured waves per case, alternating order.

| Images | A P50 | B P50 | A P95 | B P95 |
| --- | ---: | ---: | ---: | ---: |
| Cat | 118.965 → 116.421 | 117.660 → 114.628 | 213.843 → 208.908 | 131.427 → 132.902 |
| Cat + dog | 228.211 → 218.643 | 227.924 → 214.844 | 379.935 → 358.629 | 395.118 → 350.060 |
| All three | 637.087 → 628.473 | 632.592 → 631.332 | 1051.604 → 997.155 | 1056.541 → 1060.596 |

The terminal logs also show the sum of the sender's four wrap-and-send times. That sum is only part of the measured interval. Tensor dispatch can get much cheaper while image processing and copying to CUDA still dominate the wave.

## One request with PIL preprocessing

Each arm ran six warmups and 60 measurements per case, alternating order. The timer includes JPEG loading, PIL processing into BF16 patches, identity finalization, SHM wrapping, real request serialization, deserialization, mapping and a synchronized CUDA copy. The codec round trip takes place in one process.

| Images | A P50 | B P50 | A P95 | B P95 |
| --- | ---: | ---: | ---: | ---: |
| Cat | 33.020 → 32.542 | 32.988 → 32.274 | 39.057 → 36.015 | 35.046 → 36.509 |
| Dog | 22.757 → 22.412 | 28.871 → 27.586 | 27.850 → 29.023 | 35.821 → 31.232 |
| Large JPEG | 132.739 → 129.713 | 130.489 → 128.316 | 211.369 → 202.952 | 208.719 → 203.486 |
| Cat + dog | 52.985 → 51.032 | 52.694 → 51.025 | 83.899 → 81.469 | 80.406 → 80.772 |
| All three | 178.935 → 177.018 | 176.567 → 174.265 | 289.671 → 281.818 | 285.366 → 280.364 |

## One request with GPU preprocessing

The same measurement with `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1` sends UINT8 pixels through SHM. The timer also includes SGLang's CUDA resize, padding, normalization and patchification into BF16.

| Images | A P50 | B P50 | A P95 | B P95 |
| --- | ---: | ---: | ---: | ---: |
| Cat | 13.820 → 14.011 | 18.708 → 17.923 | 14.873 → 15.508 | 23.313 → 20.820 |
| Dog | 14.046 → 14.092 | 15.301 → 15.093 | 15.487 → 15.290 | 21.979 → 20.550 |
| Large JPEG | 69.079 → 67.660 | 68.214 → 65.860 | 101.634 → 91.406 | 90.448 → 84.605 |
| Cat + dog | 26.941 → 30.359 | 25.929 → 24.993 | 41.659 → 37.689 | 29.219 → 27.846 |
| All three | 89.435 → 84.953 | 88.359 → 85.132 | 124.810 → 119.591 | 125.195 → 121.850 |

## Correctness and scope

- All paired CUDA outputs matched exactly within each preprocessing backend. The checks also covered token IDs, grid dimensions, image offsets and cleanup. The two-process test compares each received request against a reference for the same case.
- The tokenizer is the Flash-1017 tokenizer pinned by the upstream processor test. No model weights are loaded. There is no vision transformer, language model or HTTP request in the timing window. These tests do not measure TTFT, generated tokens per second or the CUDA IPC/VMM device paths.
- The first runtime ended before its per-sample files were downloaded. The A summaries were recovered from Colab CLI stdout, using overlapping log excerpts. The B summaries and raw samples were transferred in hashed archives. The B medians and P95s were recalculated from the raw samples. The captures below show these logs in a terminal.

| Check | A | B | B samples |
| --- | --- | --- | --- |
| Two-process PIL | [Terminal](pilot.png) | [Terminal](ipc.png) | [JSON](ipc1.json) |
| Single-request PIL | [Terminal](pilotb.png) | [Terminal](sender.png) | [JSON](bench2.json) |
| GPU preprocessing | [Terminal](pilota.png) | [Terminal](resize.png) | [JSON](gpu1.json) |
| Regression suites | [Terminal](pilott.png) | [Terminal](tests.png) | [PR](reg2.log) and [candidate](candidate_reg.log) |

Each JSON maps a case to two arrays in PR, Stage order. Each single-request sample lists preparation, wrapping, codec and mapping, device work, then total time. Each concurrent sample lists summed wrapping and sending, then wave time. All values are milliseconds.

## Reproduce

Use a Linux CUDA environment that can import the SGLang processor, at the earlier 713ae8080a revision. Save the three scripts in the same directory, set `PROBES` to that directory and run from the SGLang checkout. The harness loads the alternate processor in memory from the same file with one device check changed. It does not edit the checkout.

```bash
export PYTHONPATH="$PWD/python:$PYTHONPATH"
export IMAGES="$PWD/examples/frontend_language/quick_start/images"
export TOKENIZER_JSON="$(python3 -c 'from huggingface_hub import hf_hub_download as get; print(get("deepseek-ai/DeepSeek-V4.1-Flash-1017","tokenizer.json",revision="1bae0e1088993b9b82de08f59de5be5a34e42170"))')"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
SAMPLES=pil.json python3 -u "$PROBES/run_t4.py"
SAMPLES=waves.json python3 -u "$PROBES/ipc_t4.py"
SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1 SAMPLES=resize.json python3 -u "$PROBES/gpu_t4.py"
```

See [run_t4.py](run_t4.py), [ipc_t4.py](ipc_t4.py) and [gpu_t4.py](gpu_t4.py). The standalone unit test commands are in the PR. The candidate suite ran against a separate code copy with the same device check changed.