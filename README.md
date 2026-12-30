# AscendOps MegaMoE on 8 × 950DT

The long-context runs use SGLang HTTP requests with a DeepInfer-style workload. No cross-framework performance comparison is implied. Flash 1214, TP8 / EP8 / attention DP8, one shared expert, resident Engram and no speculation. Both versions use the same 32-core NPUs and the same DeepGEMM-Ascend e6f54c1 build.

| Revision | Tiled | Single launch |
| --- | --- | --- |
| #61681 | 16ce4008 | 16ce4008 |
| #63113 | c66178a1 | 3e229b02 |
| #63114 | 15a634d4 | 57193323 |
| #63242 | 6b1335e6 | 6b1335e6 |
| #63338 | 377f00f8 | 377f00f8 |
| python/sglang | 082dd43c | 0e3d3f05 |

The fifth change is applied as the Engram file from #63338 (blob cbc156a6) without unrelated changes from its newer base. The four-PR GPQA run uses the single-launch revisions **without #63338**, runtime tree 29d2f97b. The gate checks and synthetic operator test use the same gate code and provider respectively. The operator probe predates the final visual fallback change. The gate probe predates the separate lookup change.

## Pure prefill

Each DP rank gets a private 126,976-token prefix, primed and checked before measurement. Each request adds 4,096 tokens and generates one. All runs use 208 measured requests per rank, a total of 1,664. The client submits requests without rate limiting. Each server has a 128-request global limit. The server's input budget of 262,144 becomes 32,768 new tokens per DP rank. Paths and request contents are omitted. The launch below leaves out the logging-only probe of the first provider's shape.

```bash
set -eu
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export SGLANG_LOG_MS=1 SGLANG_LOG_FORWARD_ITERS=1 SGLANG_WARMUP_TIMEOUT=1500
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
unset DG_MEGA_GATE_CANN_COMPAT
CHUNK=32768
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only --reasoning-parser deepseek-v4 \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' \
  --disable-shared-experts-fusion --context-length 135168 \
  --chunked-prefill-size "$((CHUNK*8))" --max-prefill-tokens 131072 \
  --enable-decoder-swa-bounded-replay --max-running-requests 128 \
  --mem-fraction-static 0.875 --max-total-tokens 262144 \
  --random-seed 61681 --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
  --host 127.0.0.1 --port 30178 --dist-init-addr 127.0.0.1:21081 2>&1 | tee "p-$CHUNK.log"
```

Run in the same directory after the health check succeeds.

```bash
curl -fsS http://127.0.0.1:30178/health
python3 benchmark_p8.py --chunk 32768 --in-flight-per-rank 48 --log p-32768.log --out result-48
```

Each JSON reports the final 10 consecutive full DP0 intervals with work queued at both ends, after 5 warm-up steps. All-rank totals are aligned by forward index. The CSV files show every eligible DP0 interval and mark the selected ten.

With 48 client workers per rank, the single-launch window includes an 8.146 s interval. DP2 had only six requests in that batch. The tiled run also had a 17.435 s step, outside its DP0 window. Keep both the DP0 throughput and full-client wall times when interpreting the result.

## Other files

* gate.log records exact comparisons and peak allocation for the eager gate. One full reference output retained for comparison is subtracted from the second peak.
* operator.log records exact agreement across ranks for synthetic packed weights and rank 0 timing after five warmups. Each full-size timing averages ten calls.
* unit.log summarizes CPU-hosted checks. merge-check.log covers squash order on upstream 6d1222c9.
* gpqa.log is the evaluator summary for one all-enabled configuration. It has no paired CANN run.

## Mixed serving

The mixed runs used 8,192 prefill rows per rank, 2,228,224 KV tokens, full decode graphs (1, 2, 4, 8, 12 and 16 per rank), eager prefill and no path logging. The host and model are the same as above. Each pass sent eight waves for each case. Round zero requested log probabilities and is excluded from performance summaries. The second pass followed a cache flush. Every request had zero prefix hits. No traffic rate cap was used.

| Case | Input tokens / output tokens | Concurrency |
| --- | --- | ---: |
| tiny | 128 / 32 | 1 |
| decode8 | 256 / 64 | 8 |
| decode128 | 64 / 64 | 128 |
| 4k | 4,096 / 1 | 8 |
| edge | 4,097 / 1 | 8 |
| 8k | 8,192 / 1 | 8 |
| skew | 8,192, 4,097, 4,096, 255, 128, 17, 1 / 1 | 7 |

The mixed.csv file reports whole-wave throughput, plus mean per-request latency for each wave. For throughput, take the median of rounds 1–7 within each case and pass. Use input tokens/s for single-token completions and output tokens/s for generation.
