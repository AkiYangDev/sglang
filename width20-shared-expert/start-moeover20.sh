#!/usr/bin/env bash
set -eo pipefail
cd /a3
source env.sh
export PYTHONPATH=/a3/r52/python:$PYTHONPATH
export SGLANG_NPU_MEGA_MOE_FAST_PREP=1
export SGLANG_NPU_DSV41_PAGED_INDEXER=1
umask 077
if [ ! -s /a3/.admin ];then python3 -c "import secrets; print(secrets.token_hex(32))" > /a3/.admin;fi
export SGLANG_ADMIN_API_KEY=$(cat /a3/.admin)
export MODEL_PATH=/weights
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=320
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0
export TRANSFORMERS_VERBOSITY=error
export HCCL_SOCKET_IFNAME=lo
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61000}
export GLOO_SOCKET_IFNAME=lo
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export SGLANG_SWA_EVICTION_INTERVAL=4
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export HCCL_BUFFSIZE=128
export DEEPEP_HCCL_BUFFSIZE=960
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=0
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export MEM_FRACTION=${MEM_FRACTION:-0.955}
export MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-256}
export MAX_PREFILL_TOKENS=131072
export CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-4096}
export SPEC_BLOCK_SIZE=${SPEC_BLOCK_SIZE:-19}
export NUM_DRAFT_TOKENS=${NUM_DRAFT_TOKENS:-20}
export PD_INTERVAL=${PD_INTERVAL:-2}
export MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-155648}
export CONTEXT_LENGTH=139264
PORT=30000
SERVED_MODEL_NAME=dsv4
TP_SIZE=16
ATTN_DP_SIZE=16
TOKENIZER_WORKERS=16
GRAPH_BS="1 4 8 10 12 14 16"
echo $$ > /a3/launch.pid
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attention-backend ${ATTENTION_BACKEND:-dsv4} \
  --attn-dp-size "$ATTN_DP_SIZE" \
  --enable-dp-lm-head \
  --watchdog-timeout 9000 \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --mem-fraction-static "$MEM_FRACTION" \
  --max-prefill-tokens "$MAX_PREFILL_TOKENS" \
  --max-total-tokens ${MAX_TOTAL_TOKENS:-98304} \
  --context-length ${CONTEXT_LENGTH:-69632} \
  --swa-prefix-tails 4 \
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
  --reasoning-parser deepseek-v4 \
  --language-model-only \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_max_tokens_per_rank":320}' --speculative-moe-a2a-backend ascend_ops --disable-shared-experts-fusion \
  --enable-metrics \
  --enable-cache-report \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "$MODEL_PATH" \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-attention-backend ascend \
  --speculative-num-draft-tokens "$NUM_DRAFT_TOKENS" \
  --speculative-dspark-block-size "$SPEC_BLOCK_SIZE" \
  --prefill-decode-interval "$PD_INTERVAL" --min-free-slots-delay 1 \
  --cuda-graph-bs-decode $GRAPH_BS \
  --tokenizer-worker-num "$TOKENIZER_WORKERS" \
  --ep-size 16 --enable-eplb --ep-dispatch-algorithm dynamic --eplb-rebalance-num-iterations 256 --expert-distribution-recorder-buffer-size 64 --eplb-rebalance-layers-per-chunk 4 \
  --load-balance-method round_robin \
  --speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
  --skip-server-warmup \
  --disable-prefill-cuda-graph
