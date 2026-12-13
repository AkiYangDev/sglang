#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")"
source ./init.sh
export BASE=$PWD
if [[ ! -s admin.key ]]; then (umask 077; set -C; openssl rand -hex 24 >admin.key);fi
export SGLANG_ADMIN_API_KEY=$(cat admin.key)
export P_PORT=31151 D_PORT=31152 ROUTER_PORT=31153 BOOTSTRAP_PORT=31155
unset ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE
export MF_DEVICE_URMA_ENABLE_UBOE=1 MF_HYBM_USE_VMM_SEGMENT=1 MF_LOG_LEVEL=2
export TRANSFER=ascend
export HCCL_DETERMINISTIC=strict
ROLE=${1:?pass prefill, decode, or router}
P_HOST=${P_HOST:?set P_HOST}
D_HOST=${D_HOST:?set D_HOST}
NIC_IFNAME=${NIC_IFNAME:-}

[[ "$P_HOST" != "$D_HOST" ]] || { echo 'Expected two hosts' >&2; exit 2; }
MODEL_PATH=${MODEL_PATH:-}
SGLANG_REVISION=b4507d7a679b0a772b9590dba3f24b1f7533194e
CONTEXT_LEN=${CONTEXT_LEN:-139264}

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
if [[ ${SYNC_DEBUG:-0} == 1 && $ROLE != router ]]; then export ASCEND_LAUNCH_BLOCKING=1; fi
show() { printf ' %q' "$@"; printf '\n'; }
if [[ $ROLE == router ]]; then
  cmd=(sgl-router --model-id dsv4 --no-tokenizer
      --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT"
      --host 127.0.0.1 --port "$ROUTER_PORT"
      --request-timeout-secs 3600 --stream-idle-timeout-secs 3600
      --stale-request-timeout-secs 7200 --retry-max-attempts 1)
  show "${cmd[@]}"
  [[ ${DRY_RUN:-0} != 1 ]] || exit 0
  exec "${cmd[@]}"
fi

[[ $ROLE == prefill || $ROLE == decode ]]
: "${MODEL_PATH:?set MODEL_PATH}" "${NIC_IFNAME:?set NIC_IFNAME}"
test -f "$MODEL_PATH/config.json"
test -r /etc/hccn.conf || { echo 'Expose the local UBoE device addresses at /etc/hccn.conf' >&2; exit 1; }
if [[ $ROLE == prefill ]]; then
  git -C "$SGLANG_REPO" apply --reverse --check "$PWD/pr1508.patch"
fi
[[ "$(git -C "$SGLANG_REPO" rev-parse HEAD)" == "$SGLANG_REVISION" ]] || { echo "Expected $SGLANG_REVISION"; exit 1; }
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=300 HCCL_OP_EXPANSION_MODE=AIV ACL_DEVICE_SYNC_TIMEOUT=300
export HCCL_SOCKET_IFNAME="$NIC_IFNAME" GLOO_SOCKET_IFNAME="$NIC_IFNAME"
export HCCL_BUFFSIZE=400 STREAMS_PER_DEVICE=32 TRANSFORMERS_VERBOSITY=error
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0 SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DSV4_GRAPH_MAX_SEQ="$CONTEXT_LEN"
export ASCEND_MF_STORE_URL=${ASCEND_MF_STORE_URL:-tcp://$P_HOST:24670}
export ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL:-device_urma}
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-$BASE/cannbot_cache}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$BASE/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$BASE/triton_cache}
export CCACHE_DIR=${CCACHE_DIR:-$BASE/ccache}
export CCACHE_TEMPDIR=${CCACHE_TEMPDIR:-$CCACHE_DIR/tmp}
[[ ${DRY_RUN:-0} == 1 ]] || mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR" "$CCACHE_TEMPDIR"

common=(--model-path "$MODEL_PATH" --served-model-name dsv4
    --context-length "$CONTEXT_LEN" --page-size 128 --trust-remote-code --device npu
    --attention-backend dsv4 --enable-dp-lm-head --watchdog-timeout 9000
    --kv-cache-dtype auto --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}'
    --reasoning-parser deepseek-v4 --language-model-only --disaggregation-transfer-backend "$TRANSFER"
    --tp-size 8 --attn-dp-size 8 --nccl-port 31157 --base-gpu-id 0
    --max-total-tokens 524288 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph)

spec=(--speculative-algorithm DSPARK --speculative-draft-attention-backend ascend
    --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5)

if [[ $ROLE == prefill ]]; then
  export SGLANG_HICACHE_HOST_MEM_BACKEND=acl
  export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=${L3_DIR:?persistent local directory on SSD}
  export SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=42949672960
  export SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=32212254720
  mkdir -p "$SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"
  export SGLANG_HOST_IP="$P_HOST" DEEPEP_HCCL_BUFFSIZE=2048
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${P_DISPATCH:-150}
  export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
  role=(--host "$P_HOST" --port "$P_PORT" --disaggregation-mode prefill
      --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" --disable-decode-cuda-graph
      --mem-fraction-static "${P_MEM_FRACTION:-0.84}" --max-running-requests "${P_MAX_RUNNING:-64}"
      --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" --chunked-prefill-size "${P_CHUNK:-32768}"
      --max-prefill-tokens 131072 --load-balance-method round_robin --ep-dispatch-algorithm static
      --enable-hierarchical-cache --hicache-io-backend kernel_ascend --hicache-mem-layout layer_first
      --hicache-ratio 1.5 --hicache-storage-backend file --hicache-write-policy write_through
      --hicache-storage-prefetch-policy wait_complete)
else
  export SGLANG_HOST_IP="$D_HOST" DEEPEP_HCCL_BUFFSIZE=1800
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${D_DISPATCH:-150}
  export SGLANG_NPU_USE_MULTI_STREAM=1
  role=(--host "$D_HOST" --port "$D_PORT" --disaggregation-mode decode
      --disable-radix-cache --prefill-max-requests 1 --chunked-prefill-size -1
      --mem-fraction-static "${D_MEM_FRACTION:-0.84}" --max-running-requests "${D_MAX_RUNNING:-64}"
      --cuda-graph-bs-decode 1 2 4 6 8 12)
fi

moe=(--ep-size 8 --moe-a2a-backend ascend_ops
     --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}')
cmd=(python3 -m sglang.launch_server "${common[@]}" "${role[@]}" "${moe[@]}" "${spec[@]}")
printf 'revision=%s role=%s transfer=%s NIC=%s MoE=%s sync=%s\n' \
  "$SGLANG_REVISION" "$ROLE" "$TRANSFER" "$NIC_IFNAME" ascend_ops "${SYNC_DEBUG:-0}"
show "${cmd[@]}"
[[ ${DRY_RUN:-0} != 1 ]] || exit 0
python3 - <<'PY'
import importlib.util, os, pathlib
spec=importlib.util.find_spec('sglang')
if not spec or not spec.origin: raise SystemExit("Cannot resolve sglang")
path=pathlib.Path(spec.origin).resolve()
print("sglang import:", path, flush=True)
if not path.is_relative_to((pathlib.Path(os.environ["PYTHONPATH"].split(":")[0])/"sglang").resolve()):
    raise SystemExit("sglang import does not match the checkout")
PY
exec "${cmd[@]}"
