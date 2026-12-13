#!/bin/bash
set -eo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the model directory}"
: "${SGLANG_PATH:?Set SGLANG_PATH to the checkout python directory}"
test -f "$MODEL_PATH/config.json"
test -f "$SGLANG_PATH/sglang/launch_server.py"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_PATH:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cache="${P_CACHE_DIR:-$HOME/.cache/sglang-p-dp8}"
mkdir -p "$cache"
export XDG_CACHE_HOME=$cache TRITON_CACHE_DIR=$cache/triton TORCH_EXTENSIONS_DIR=$cache/torch DG_JIT_CACHE_DIR=$cache/deepgemm CANNBOTDSL_CACHE_DIR=$cache/cannbotdsl SGLANG_DG_CACHE_DIR=$cache/sgldg
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE
export HCCL_DETERMINISTIC=strict
exec 9>"$cache/prefill.lock"
flock -n 9
test "$(npu-smi info |grep -c 'No running processes found in NPU')" = 8 || { echo 'Eight idle NPUs required.' >&2; exit 1; }
unset HCCL_HOST_SOCKET_PORT_RANGE
export GLOO_SOCKET_IFNAME=lo HCCL_EXEC_TIMEOUT=300 OMP_NUM_THREADS=2
export HCCL_CONNECT_TIMEOUT=300
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error
export HCCL_SOCKET_IFNAME=lo
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export HCCL_BUFFSIZE=300
export DEEPEP_HCCL_BUFFSIZE=3086
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export TOKENIZERS_PARALLELISM=true
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=386
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_DSV4_DBG_ATTN=1
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name dsv4 \
  --host 127.0.0.1 --port 30000 \
  --tp-size 8 --ep-size 8 --context-length 139264 \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attention-backend dsv4 \
  --attn-dp-size 8 \
  --enable-dp-lm-head \
  --enable-decoder-swa-bounded-replay \
  --enable-encoder-swa-bounded-replay \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --disable-radix-cache \
  --watchdog-timeout 9000 \
  --max-running-requests 384 \
  --mem-fraction-static 0.84 \
  --max-prefill-tokens 131072 \
  --max-total-tokens 600000 \
  --chunked-prefill-size 65536 \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
  --reasoning-parser deepseek-v4 \
  --language-model-only \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
  --enable-metrics --enable-cache-report --skip-server-warmup \
  --tokenizer-worker-num 8 \
  --prefill-decode-interval 0 \
  --prefill-decode-interval-min-bs 0 \
  --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 32 34 36 40 48 52 58 64
