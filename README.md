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

After benchmarking, #61681 advanced to `748995a4` and #63242 to `dad116d5`. With the same #63113, #63114 and Engram changes, the new five-PR runtime tree is `0f98f617`. All 120 squash orders agreed on upstream `67f19a30`. The timing and GPQA results below retain the exact earlier revisions.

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

Repeat on fresh servers with `--in-flight-per-rank 112 --out result-112` and a fresh server log. The first pair ran single launch first, the second pair ran tiles first. The repeat files carry a `-repeat` suffix.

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


**Long-context prefill.** Each run completed 1,664 requests with 126,976 cached tokens, 4,096 new tokens and one output token per request. The server processes up to 32,768 new tokens per rank per step. DP0 measures ten consecutive full intervals with requests queued, after five warm-up steps. The client rate includes the entire request window. Both rates are new tokens/s per card.

| Clients per rank | DP0 tiled → single | Change | Client tiled → single | Change |
| --- | ---: | ---: | ---: | ---: |
| 48 | 16,039.16 → 13,808.10 | -13.91% | 9,141.72 → 9,609.15 | +5.11% |
| 112 | 15,936.97 → 18,638.30 | +16.95% | 9,996.63 → 10,258.06 | +2.62% |

The first single-launch DP0 window included an 8.146 s step when DP2 only had six requests. The tiled server also had a 17.435 s step outside its selected window. For the second pair we reversed launch order and increased client concurrency to keep all ranks supplied. All eight ranks processed the full 327,680 new tokens each over both ten-interval windows. The scheduler rate excludes startup and drain. Comparing the whole client window gives a smaller gain. This reproduces a DeepInfer-style workload through SGLang HTTP.

## Decode isolation

The operator and serving probes are separate from the unmodified mixed serving results.

* The operator probe runs eight EP ranks with fixed BF16 inputs, fixed Top-6 routes and identical packed synthetic weights. The first column following CONFIG is the buffer label, then capacity, MiB, requested low-latency mode, core count and whether URMA rows were prepared. The 4,096-row auto and forced HT runs and the two 8,192-row HT runs each have separate buffers. MEASURE records rows, round, order within round, buffer label and rank 0 NPU event time in microseconds per call. Rows 0 means only rank 0 has one row. Each round uses three warm-up replays followed by 16 timed replays of eight calls. The order rotates and reverses. EXACT means every rank matched the BF16 reference before and after timing.
* For a full-model diagnostic, the five-PR server captures two full decode graphs per bucket in one process per rank. Only the MegaMoE workspace capacity differs. Both graphs use general Combine. All other model weights, KV limits and prefill code stay fixed. This temporary instrumentation is outside the PR. Between waves the client selects the graph, flushes the prefix cache and sends identical prompts in paired waves with alternating order. Even arm codes select 4,096 and odd ones select 8,192. Round zero warms up the server. Rank 0 records NPU events around replay, outside input preparation and sampling. Client times include HTTP streaming. Compare within pairs because these diagnostic timings include instrumentation. Dynamic batching at 128 can produce different schedules.
* Percent changes for the isolation runs are medians of within-pair percentage changes. Confidence intervals resample whole pairs 5,000 times with a fixed seed and use the 2.5th and 97.5th percentiles. They describe the observed pairs on one host. Neither this test nor its event timings compare 28-core LL against HT.

**Decode isolation.** On eight 32-core 950DT NPUs, the synthetic MegaMoE graph took 139.76 → 139.22 µs per call at one row per rank and 522.55 → 520.84 µs at 16 rows. With only rank 0 active, it took 68.78 → 69.65 µs. All synthetic outputs matched the BF16 reference.

A separate instrumented Flash 1214 server alternated two decode graphs in the same workers. Only the workspace capacity changed (4,096 → 8,192). Each load used 12 matched pairs with alternating order, equal prompts and zero cache hits. The table gives the median within-pair change and a 95% paired bootstrap interval. Positive numbers mean higher latency.

| Concurrency | Client TPOT change | Mean rank 0 graph time change |
| ---: | ---: | ---: |
| 1 | +0.60% [−0.61, +2.03] | +1.01% [−0.71, +4.44] |
| 8 | +0.72% [−0.21, +2.46] | +1.28% [−0.61, +3.44] |
| 128 | +0.14% [−4.26, +0.75] | −0.01% [−0.30, +0.54] |

The 6.25% single-request TPOT increase seen on the separate-server replay did not reproduce under this control. Small regressions remain possible. At concurrency 128, dynamic batching changed some generated sequences. This timing exercise does not establish numerical equivalence.

**Scope.** No URMA channels were prepared on this 32-core EP8 host. Both capacities used [general Combine](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/jit_kernels/mega_moe.hpp#L39-L59). On 28-core EP8, expanding a mixed worker beyond 4,096 can switch MTE from low latency to general Combine and slow small decode batches. The 32-core results do not cover that switch. A fixed-role decode worker with a request limit can retain a smaller buffer.
