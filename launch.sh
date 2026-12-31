#!/usr/bin/env bash
set -euo pipefail
variant=${1:?main, ref, combo, route, plain, gate or moe}
: "${SRC_ROOT:?parent directory created by assemble.sh}"
: "${MODEL_PATH:?DeepSeek V4.1 Flash checkpoint}"
: "${SGLANG_ADMIN_API_KEY:?set the same random key in server and client terminals}"
case "$variant" in
    main|route) src=$variant; gate=0 ;;
    ref|combo) src=$variant; gate=1 ;;
    gate) src=combo; gate=1 ;;
    moe|plain) src=combo; gate=0 ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$SRC_ROOT/$src/python:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH"|tr ":" "\n"|grep -v /devlib/device|paste -sd:)
export CANNBOTDSL_CACHE_DIR=${TMPDIR:-/tmp}/dsl93-$variant TORCH_EXTENSIONS_DIR=${TMPDIR:-/tmp}/ext93-$variant
mkdir -p "$CANNBOTDSL_CACHE_DIR"
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 SGLANG_WARMUP_TIMEOUT=1500 SGLANG_NPU_ENGRAM_PREFILL_REDUCE_ROWS=512
unset DG_MEGA_GATE_CANN_COMPAT
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=$gate
cfg='{"prefill":"fused_op","decode":"fused_op"}'
if [[ $variant == ref ]];then export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1;fi
if [[ $variant == combo || $variant == ref || $variant == moe ]]; then
  cfg='{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
fi
echo "$variant $cfg gate=$gate DG_MEGA_GATE_CANN_COMPAT=unset"
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only --reasoning-parser deepseek-v4 \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$cfg" \
  --disable-shared-experts-fusion --context-length 32768 \
  --chunked-prefill-size 8192 --max-running-requests 32 --stream-interval 1 \
  --mem-fraction-static 0.875 --max-total-tokens 262144 --random-seed 61681 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 4 --cuda-graph-bs-decode 1 2 4 \
  --host 127.0.0.1 --port 30178 --dist-init-addr 127.0.0.1:55781
