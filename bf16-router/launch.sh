#!/bin/bash
set -eo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the DeepSeek-V4.1-Flash-1214 checkpoint}"
export SGLANG_ADMIN_API_KEY=$(cat .admin-key)
case "$1" in
  native) gate=0; bf16=0 ;;
  default) gate=1; bf16=0 ;;
  fixed) gate=1; bf16=1 ;;
  *) echo "Use native, default, or fixed"; exit 2 ;;
esac
export DG_MEGA_GATE_BF16_ROUTER=$bf16
export HOME="$PWD/runs/$1"
mkdir -p "$HOME"
unset XDG_CACHE_HOME
export PYTHONDONTWRITEBYTECODE=1 TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH"|tr ':' '\n'|grep -v /devlib/device|paste -sd:)
export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$PWD/dsl93}" TORCH_EXTENSIONS_DIR=$PWD/ext93
mkdir -p "$CANNBOTDSL_CACHE_DIR"
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=240 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTHONPATH="$PWD/stack/python:$PWD/pkg:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_WARMUP_TIMEOUT=1500 SGLANG_NPU_ENGRAM_PREFILL_REDUCE_ROWS=512
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=$gate
cfg='{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
echo "gate=$gate bf16=$bf16"
python3 -c 'import sglang,deep_gemm; print(sglang.__file__,deep_gemm.__file__)'
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$cfg" \
  --disable-shared-experts-fusion --context-length 8192 \
  --chunked-prefill-size 1024 --max-running-requests 16 \
  --mem-fraction-static 0.875 --max-total-tokens 24576 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 2 --cuda-graph-bs-decode 1 2 \
  --host 127.0.0.1 --port 30168 --dist-init-addr 127.0.0.1:24610
