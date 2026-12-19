#!/bin/bash
(
set -eo pipefail
export MODEL_PATH=/weights
export SGLANG_PATH="$PWD/sglang/python"
mkdir -p "$PWD/cache"
driver=/usr/local/Ascend/driver/lib64
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_PATH:$PWD/dg-ep8":$PYTHONPATH
export CPLUS_INCLUDE_PATH="/usr/include/aarch64-linux-gnu/c++/11"
export DG_USE_LOCAL_VERSION=0
export DG_EP8_NETWORK_LAYER_INDEX=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$PWD/cache" TRITON_CACHE_DIR="$PWD/cache"/triton TORCH_EXTENSIONS_DIR="$PWD/cache"/torch DG_JIT_CACHE_DIR="$PWD/cache"/deepgemm CANNBOTDSL_CACHE_DIR="$PWD/cache"/cannbotdsl SGLANG_DG_CACHE_DIR="$PWD/cache"/sglang
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE

export HCCL_DETERMINISTIC=strict
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=600 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=400 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=0 SGLANG_NUMA_BIND_V2=0 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=2 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGL_IDLE_COALESCE_MS=1100 SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_NPU_DSV41_MEGA_MHC_DECODE=1 SGLANG_NPU_DSV41_DEEPGEMM_MOE=1 SGLANG_NPU_DSV41_VERIFY_OVERLAP=1
export SGLANG_NPU_DSV41_DP_FOLD_ACCEPT=1 SGLANG_NPU_DSPARK_DP_REFILL=0
export SGLANG_NPU_DSPARK_BF16_WO_A=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0 FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1 SGLANG_NPU_DIRECT_DSPARK_SPARSE=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=240
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048 DEEPEP_HCCL_BUFFSIZE=1800

python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30000 \
 --tp-size 8 --numa-node 3 3 3 3 1 1 1 1 --attn-dp-size 8 --enable-dp-lm-head --enable-dp-attention-local-control-broadcast --tokenizer-worker-num 16 --pp-max-micro-batch-size 72 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --max-running-requests 640 --load-balance-method total_requests --swa-prefix-tails 16 --context-length 135168 --max-total-tokens 262144 --mem-fraction-static 0.84 \
 --max-prefill-tokens 131072 --chunked-prefill-size 16384 --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_max_tokens_per_rank":2048}' \
 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --prefill-decode-interval 52 --prefill-decode-interval-min-bs 16 \
 --speculative-algorithm DSPARK --speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
 --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 4 --speculative-dspark-block-size 3 \
 --cuda-graph-bs-decode 1 2 4 6 8 10 12 16 20 24 28 32 36 38 40 42 44 46 48 50 52 54 56 58 60 62 64 68 72 76 80 --watchdog-timeout 1800 --skip-server-warmup
)
