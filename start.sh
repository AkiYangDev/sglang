#!/bin/bash
set -eo pipefail
export MODEL_PATH="${MODEL_PATH:-/weights}"
: "${SGLANG_PATH:?Set SGLANG_PATH to the SGLang repository root}"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$SGLANG_PATH/python:$PYTHONPATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-$(python3 -c 'import secrets; print(secrets.token_hex(32))')}"
umask 077
printf "%s" "$SGLANG_ADMIN_API_KEY" > .admin
export XDG_CACHE_HOME="$PWD/cache"
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=0
export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1400
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_DSPARK_FOLDED_PROPOSAL=1
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=1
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
export SGLANG_DSV4_GRAPH_MAX_SEQ=135168
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export HCCL_IF_BASE_PORT=61800

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150
export SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE=1
export SGLANG_NPU_DSPARK_BF16_WO_A=1
export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
export SGL_MEGA_MOE_ARCH22_IMPL=ascendc
export SGLANG_NPU_DSV41_PAGED_INDEXER=1
export SGLANG_NPU_DSV41_PAGED_INDEXER_MIN_SEQ=24576
export SGLANG_OPT_DSV41_A3_PAGE8_INDEXER=0
export SGLANG_OPT_DSV41_A3_PAGED_VERIFY_INDEXER=1
export SGLANG_OPT_DSV41_A3_PAGED_EXTEND_INDEXER=1
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY=1
export SGLANG_OPT_DSV41_A3_PACKED_GATE=1
export SGLANG_OPT_DSV41_A3_GATE_DRAW_OVERLAP=1
export SGLANG_OPT_DSV41_A3_VERIFY_FUSION=1
export SGLANG_OPT_DSV41_A3_ENGRAM_PREFETCH=1
export SGLANG_OPT_DSV41_A3_DP_INFLIGHT=1
export SGLANG_OPT_DSV41_A3_DP_FEEDBACK=1
export SGLANG_OPT_DSV41_A3_EPLB_SHARD=1
export SGLANG_OPT_DSV41_A3_EPLB_LOAD_WINDOW=1
export SGLANG_OPT_DSV41_A3_MHC_GATE_OVERLAP=1
export SGLANG_OPT_DSV41_A3_MHC_Q_OVERLAP=1
export SGLANG_OPT_DSV41_A3_VERIFY_MASK=1
export SGLANG_OPT_DSV41_A3_EPLB_BOOTSTRAP=1
export SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE=128
export SGLANG_OPT_DSV41_A3_VERIFY_PAGES=1
export SGLANG_OPT_DSV41_A3_DSPARK_MC2=1
export SGLANG_OPT_DSV41_A3_METADATA_GRAPH=0
export SGLANG_NPU_MEGA_MOE_FAST_PREP=1
export SGLANG_NPU_MEGA_MOE_FUSE_SHARED_EXPERT=1
export SGLANG_NPU_A3_FUSED_ENGRAM_GATE=1
export SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH=1
export SGLANG_NPU_DSPARK_MEGA_MHC=1
export SGLANG_OPT_SCHEDULER_SHM_SYNC=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_NPU_USE_FIAS_V2_BSND=1
export SGLANG_DSPARK_FUSED_ACCEPT_TAIL=1
export SGLANG_OPT_DSV41_DSPARK_POST_FOLD=1
export SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
export SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGL_IDLE_COALESCE_MS=2000
export SGL_IDLE_COALESCE_QUIET_MS=300
export SGL_CHARGE_SHORT_CACHE_HITS=1

exec python3 -u -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name dsv4 \
  --host 127.0.0.1 --port 30000 \
  --tp-size 16 --page-size 128 --trust-remote-code --device npu \
  --attention-backend dsv4 --attn-dp-size 16 --enable-dp-lm-head \
  --watchdog-timeout 1200 --max-running-requests 400 --mem-fraction-static 0.86 \
  --max-total-tokens 172032 --swa-full-tokens-ratio 0.16 \
  --max-prefill-tokens 1048576 --chunked-prefill-size 65536 --context-length 135168 \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
  --reasoning-parser deepseek-v4 --language-model-only \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
  --engram-config '{"placement":"cpu","replication":"per_node"}' \
  --speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
  --speculative-moe-a2a-backend ascend_ops --deepep-mode auto \
  --disable-shared-experts-fusion --enable-metrics --enable-cache-report \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "$MODEL_PATH" \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-attention-backend ascend \
  --speculative-num-draft-tokens 6 \
  --speculative-dspark-block-size 5 \
  --prefill-decode-interval 16 \
  --min-free-slots-delay 0 \
  --cuda-graph-bs-decode 1 4 8 12 16 18 19 20 21 22 23 24 25 \
  --load-balance-method total_requests --load-snapshot-publish-interval 1 \
  --enable-eplb \
  --ep-num-redundant-experts 64 \
  --ep-dispatch-algorithm dynamic \
  --eplb-rebalance-num-iterations 800 \
  --tokenizer-worker-num 32 --detokenizer-worker-num 8
