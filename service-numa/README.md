# CPU placement and image warmup on Ascend 910C

[Runtime at 992f00b7bf](https://github.com/sgl-project/sglang/commit/992f00b7bfe8412c8c63c29e294099f104efcf60) · [Vision operators at fed157c291](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90) · [Earlier standalone MindStudio trace](../host-submission)

## What changed in the service

The same DeepSeek-V4.1-Flash-1214 W4A8 model served a fixed sequence of local streaming requests. With workers bound to NUMA nodes, 31 of 32 single-image requests and 31 of 32 triples returned their first content token sooner. All eight text controls improved too. **Treat this as a deployment result for this host.** It includes the language model, scheduler, communication and HTTP.

Each arm served 72 measured requests after six warmups. All 144 answers matched, including all repeated animals in order. Every pair had identical prompt and completion lengths. Times are in ms.

| Request | Default TTFT P50 | Bound P50 | Default TTFT P95 | Bound P95 | Median paired saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| One photo × 32 | 523.61 | 493.61 | 556.65 | 514.74 | 23.83 |
| Three photos × 32 | 545.27 | 511.42 | 586.85 | 540.04 | 33.26 |
| Text × 8 | 493.17 | 469.42 | 535.59 | 487.22 | 25.52 |

The last column takes the median of per-request differences. For example, the difference between the single-image medians is 30.00 ms. The median of the 32 individual differences is 23.83 ms. Subtracting the text result would mix different prompt lengths and different language-model work.

| Request | Default E2E P50 | Bound P50 | Default E2E P95 | Bound P95 |
| --- | ---: | ---: | ---: | ---: |
| One photo | 732.12 | 697.34 | 768.25 | 721.28 |
| Three photos | 1940.44 | 1825.98 | 2298.57 | 2144.90 |
| Text | 706.67 | 671.39 | 756.59 | 700.66 |

**Limits.** Default ran first and bound ran second, one service launch each. The second launch could reuse compiled extensions. Both completed warmup. The change reduced the allowed CPU set as well as changing its location. The eight text samples make text P95 the maximum. The first two arms provide no capture timestamps. No cross-engine comparison or throughput estimate follows from this test.

## Why the slowest single request survived placement

The slowest single photo had the same zero-based index in both launches. Request 15 took **648.99 ms** by default and **637.86 ms** with binding. Nearest-rank P95 for 32 samples selects the second-slowest request, so it misses this spike.

In a third launch with binding, we recorded monotonic timestamps around each local and sharded `_capture` call. We appended five copies of the same single-photo request to the six warmups on DP rank 0, then replayed the same 72 measured requests. On a separate DP group in that launch, rank 1 received the first 18 requests of the original sequence as a diagnostic control. It started with a fresh graph state for these photos. The control checks event placement across requests. Do not use different ranks to estimate speedup.

| Diagnostic run | Sharded capture index | Four overlapping host calls, ms each | TTFT on that request | TTFT on the tenth measured request |
| --- | ---: | ---: | ---: | ---: |
| Original sequence, DP 1 | 15 | 83.37–85.80 | 596.09 | 596.09 |
| Five extra singles, DP 0 | 10 (warmup) | 87.77–89.87 | 580.35 | 481.68 |

Times are in ms. [Control requests](control.csv) · [Control capture events](control_captures.csv) · [Prewarmed capture events](captures.csv). Each event uses the local client's monotonic timestamp immediately before calling the request function as time zero. The four workers overlap. The intervals describe host calls and cannot be added or interpreted as device compute time.

**How to count reuse.** The [910C admission rule](https://github.com/sgl-project/sglang/blob/992f00b7bfe8412c8c63c29e294099f104efcf60/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py) requires six agreed eager runs for this sharded graph. Before index 15, five requests explicitly ask for a single photo. Request 9 contains the same photo three times. Deduplication can leave one image for the encoder, bringing the count to six. With five extra singles, the seventh eligible use occurs during warmup. These traces locate the capture in the diagnostic launch. The original two launches were uninstrumented.

| Bound service after additional warmup | TTFT P50 | TTFT P95 | E2E P50 | E2E P95 |
| --- | ---: | ---: | ---: | ---: |
| One photo × 32 | 478.53 | 488.76 | 673.80 | 692.00 |
| Three photos × 32 | 501.25 | 519.98 | 1789.72 | 2098.87 |
| Text × 8 | 459.21 | 468.83 | 654.99 | 674.68 |

All 72 measured answers and all 18 diagnostic control answers matched. Maximum single-image TTFT was 488.85 ms. Five extra requests cost **3.48 s** of cumulative HTTP time before traffic, excluding cache flushes. This moves capture out of the measured window. It makes sense only for recurring grids on the DP groups that will receive them. Low-reuse deployments should first test the default of no capture. We left graph admission and service defaults unchanged.

Run the following clients sequentially after a fresh bound launch. To record the same markers, time both calls to `self._capture(...)` in `dsv41_vit_graph.py` with `time.monotonic_ns()` in each worker and log the timestamps after each call. Match to client request intervals on the same monotonic clock. The request envelope includes JSON serialization, while TTFT starts after serialization. The replay client below runs without instrumentation by default.

```bash
python3 replay.py "$IMAGES" --extra-singles 5 > prewarmed.jsonl
python3 replay.py "$IMAGES" --control > control.jsonl
```

## Reproduce on a dedicated test instance

The test used one Ascend 910C node with 16 logical devices, CANN 9.3.0.P253 B200, PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. It ran the PR's Python package with the Python operators from #1291 over a 2026.11.0.post4 wheel, and a C++20 Triton launcher. The vision tower runs in BF16. Attention uses four groups of four ranks, with EP16. Language-model graphs, speculation and thinking were off.

Use the W4A8 checkpoint with both Engram tables and the rotation weights. Set `MODEL_PATH` and a private `SGLANG_ADMIN_API_KEY` in the server and client shells. Run each arm in a fresh process. The commands below target a single host using loopback.

First select one placement in Bash. The default arm had no affinity arguments.

```bash
unset SGLANG_NUMA_BIND_V2
placement=()
```

For the bound arm, **check your topology first**. The test machine mapped each consecutive pair of ranks to the same node in the order below. Here we used the in-process binding helper with libnuma. The scheduler main thread and its ACL submission thread had matching masks for all 16 ranks. Each default mask contained 640 logical CPUs. Each bound mask contained 80, with two ranks per node.

```bash
export SGLANG_NUMA_BIND_V2=0
placement=(--numa-node 0 0 1 1 2 2 3 3 4 4 5 5 6 6 7 7)
```

Start the server with the selected placement.

```bash
export OMP_NUM_THREADS=2
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=4
export SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1
export SGLANG_USE_CUSTOM_TRITON_KERNEL_CACHE=0 SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
export HCCL_BUFFSIZE=400 DEEPEP_HCCL_BUFFSIZE=1800 TASK_QUEUE_ENABLE=1
python3 -m sglang.launch_server --model-path "$MODEL_PATH" \
  --served-model-name dsv41-1214 --device npu --quantization modelslim \
  --tp-size 16 --attn-dp-size 4 --ep-size 16 --enable-dp-lm-head \
  --attention-backend dsv4 --page-size 128 --enable-multimodal \
  --mm-enable-dp-encoder --mm-attention-backend ascend_attn \
  --image-processor-backend auto --mm-preprocess-cache-size-mb 0 \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
  --max-running-requests 32 --context-length 8192 --chunked-prefill-size 16384 \
  --enable-cache-report --mem-fraction-static 0.82 --max-total-tokens 16384 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
  --host 127.0.0.1 --port 30124 --dist-init-addr 127.0.0.1:5567 "${placement[@]}"
```

The source photos are [SGLang's quick-start examples](https://github.com/sgl-project/sglang/tree/992f00b7bfe8412c8c63c29e294099f104efcf60/examples/frontend_language/quick_start/images). We used Pillow's RGB conversion, default resize and JPEG quality 90. Supply the prepared files to [replay.py](replay.py). JPEG libraries can produce different bytes, so check the hashes for exact reproduction.

| File | Pixels | SHA-256 |
| --- | --- | --- |
| cat.jpeg | 574 × 424 | `400dba035cfeaf5a2b172e63b1fd7f3e65c7f7e84d8b18b6dca312d9814d0bd4` |
| dog.jpeg | 424 × 574 | `346d30a73991592748f1af00f1c77b196ce1a297571e78776b0c784b0a044e93` |

Wait for the service warmup to complete. From a second terminal on that host, run one client per launch. **The client flushes the server caches before each request.** Run only against your own test instance. The portable client uses the measured payloads and order. It emits JSON lines for independent reruns.

```bash
python3 replay.py "$IMAGES" > samples.jsonl
```

## Measurement details

- One outstanding request to `/v1/chat/completions`, DP rank 0, temperature 0, maximum 32 generated tokens, normal stop processing. The same eight triples, eight singles and two arithmetic controls repeat in four shuffled rounds using seed 41.
- The server disabled the image preprocessing cache. Cache flushes completed before timing. We checked both the server's prefill counts and the response's cached tokens. Both reported zero cache hits. Repeated photos in one request can still share work. Graph state survives these flushes.
- Text, single and triple prompts contained 14, 226 and 658–670 tokens. Completions used 2, 2 and 6–9 tokens respectively. Answers were uppercased, stripped of whitespace and trailing periods, then checked against the expected sequence.
- TTFT starts just before opening the HTTP request and ends at the first nonempty content delta. E2E ends after the stream terminator. The reported completion length includes a final token without streamed content, so we omit TPOT. P50 uses the median and P95 uses nearest rank. The exported table retains warmups.
- [http.csv](http.csv) contains per-request observations. Run `python3 verify.py` to check the order, token counts, answers and cache state, then print TTFT and E2E P50/P95 in ms.
