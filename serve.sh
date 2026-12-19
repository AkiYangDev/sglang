#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
: "${MODEL_PATH:?Set MODEL_PATH to the model directory}"
: "${SGLANG_PATH:?Set SGLANG_PATH to the pinned SGLang python directory}"
export MODEL_PATH
test -f "$MODEL_PATH/config.json"
test -f "$SGLANG_PATH/sglang/launch_server.py"
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-$(openssl rand -hex 24)}"
mkdir -p "$PWD/cacheF"
driver=/usr/local/Ascend/driver/lib64
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_PATH":$PYTHONPATH
if [[ -n "${SGL_KERNEL_DIR:-}" ]]; then export PYTHONPATH="$SGL_KERNEL_DIR:$PYTHONPATH"; fi
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$PWD/cacheF" TRITON_CACHE_DIR="$PWD/cacheF"/triton TORCH_EXTENSIONS_DIR="$PWD/cacheF"/torch DG_JIT_CACHE_DIR="$PWD/cacheF"/deepgemm CANNBOTDSL_CACHE_DIR="$PWD/cacheF"/cannbotdsl SGLANG_DG_CACHE_DIR="$PWD/cacheF"/sgldg
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE

exec 9>cacheF/server.lock
flock -n 9

export SGL_IDLE_COALESCE_MS=0
unset HCCL_DETERMINISTIC
export SGLANG_NPU_USE_MULTI_STREAM=1 SGLANG_LOG_EXPERT_LOCATION_METADATA=1
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=600 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=128 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=2 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048 DEEPEP_HCCL_BUFFSIZE=1800
exec python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30000 \
 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --tokenizer-worker-num 8 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --max-running-requests 128 --load-balance-method round_robin --swa-prefix-tails 128 --context-length 135168 --max-total-tokens 327680 --mem-fraction-static 0.84 \
 --max-prefill-tokens 262144 --chunked-prefill-size 210944 --prefill-max-requests 2 --pp-max-micro-batch-size 4 --enable-prefill-delayer --prefill-delayer-max-delay-passes 96 --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
 --enable-eplb --ep-dispatch-algorithm dynamic --ep-num-redundant-experts 8 --eplb-rebalance-num-iterations 8 --expert-distribution-recorder-buffer-size 8 --expert-balancedness-report-mode server_log --eplb-min-rebalancing-utilization-threshold 0.89 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --disable-decode-cuda-graph --enable-decoder-swa-bounded-replay --watchdog-timeout 1800 --skip-server-warmup
