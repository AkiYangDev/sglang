#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
ROLE=$1

# 两台机器各执行一次 init。只保存本机配置，不启动服务。
if [[ $ROLE == init ]]; then
  read -rp 'P 机业务 IP > ' P_HOST
  read -rp 'D 机业务 IP > ' D_HOST
  read -rp '本机业务网卡名 > ' NIC_IFNAME
  read -rp '本机模型目录（绝对路径）> ' MODEL_PATH
  read -rp '本机 SGLang 源码根目录（含 python/，绝对路径）> ' SGLANG_REPO
  read -rp 'P 机填本地 SSD 新空目录绝对路径，D 机直接回车 > ' L3_DIR
  test -f "$MODEL_PATH/config.json" || { echo '模型目录下找不到 config.json'; exit 1; }
  test -d "$SGLANG_REPO/python/sglang" || { echo '请填包含 python/sglang 的源码根目录'; exit 1; }
  for k in P_HOST D_HOST NIC_IFNAME MODEL_PATH SGLANG_REPO L3_DIR; do
    printf 'export %s=%q\n' "$k" "${!k}"
  done > local.env
  echo "配置已保存到 $PWD/local.env"
  exit 0
fi

case "$ROLE" in
  master|prefill|decode|router) ;;
  *) echo '用法: bash pd.sh init|master|prefill|decode|router'; exit 2 ;;
esac
source ./local.env
exec > >(tee "$ROLE.log") 2>&1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
export P_PORT=31151 D_PORT=31152 ROUTER_PORT=31153 BOOTSTRAP_PORT=31155
export BASE=$PWD TRANSFER=mooncake HCCL_DETERMINISTIC=strict
CONTEXT_LEN=139264

# 两机各生成一份传输配置，只有 P 机需要 SSD 配置。
if [[ $ROLE == master || $ROLE == decode ]]; then
  python3 - "$ROLE" <<'PY'
import json, os, sys
from pathlib import Path
is_p = sys.argv[1] == "master"
ip = os.environ["P_HOST" if is_p else "D_HOST"]
tent = {
    "metadata_type":"p2p", "rpc_server_hostname":ip, "rpc_server_port":0, "log_level":"info",
    "transports":{"memfabric":{"enable": True}, **{n: {"enable":False} for n in
        "ascend_direct rdma tcp shm gds hp_tcp fabric mnnvl nvlink".split()}},
    "policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}],
}
Path("tent.json").write_text(json.dumps(tent,indent=2)+"\n")
if is_p:
    path = Path(os.environ["L3_DIR"]).resolve()
    path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):
        raise SystemExit("Use a new empty SSD directory for a new run")
    store = {
        "master_server_address":"127.0.0.1:31482", "local_hostname":ip,
        "metadata_server":"P2PHANDSHAKE", "protocol":"ascend",
        "global_segment_size":"2gb", "local_buffer_size":134217728,
        "extra_backend_tag":"mc13ssd1", "enable_ssd_offload":True,
        "ssd_offload_path":str(path),
    }
    Path("store.json").write_text(json.dumps(store,indent=2)+"\n")
PY
fi

# CANN 和 Mooncake
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
lib=$(python3 -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("mooncake").origin).parent.parent)')
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$lib/memfabric_hybrid/lib:$lib/mooncake:$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1 MF_DEVICE_URMA_ENABLE_UBOE=1 MF_HYBM_USE_VMM_SEGMENT=1 MF_LOG_LEVEL=2
export MF_PROTOCOL=device_urma MF_STORE_PROTOCOL=device_urma MF_TRANSFER_TIMEOUT=10000
export MC_USE_TENT=1 MC_TENT_CONF="$PWD/tent.json"
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS ASCEND_MF_STORE_URL ASCEND_MF_TRANSFER_PROTOCOL
ulimit -c 0

# P1 · Mooncake Master
if [[ $ROLE == master ]]; then
  exec mooncake_master --rpc_address=127.0.0.1 --rpc_port=31482 \
    --metrics_host=127.0.0.1 --metrics_port=31483 --enable_offload=true \
    --offload_on_evict=true --eviction_high_watermark_ratio=0.000001 \
    --eviction_ratio=1 --offloading_queue_limit=300000 --default_kv_lease_ttl=5000
fi

export MOONCAKE_LOCAL_HOSTNAME=$([[ $ROLE == prefill ]] && echo "$P_HOST" || echo "$D_HOST")

# D2 · Router
if [[ $ROLE == router ]]; then
  exec sgl-router --model-id dsv4 --no-tokenizer \
      --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
      --host 127.0.0.1 --port "$ROUTER_PORT" \
      --request-timeout-secs 3600 --stream-idle-timeout-secs 3600 \
      --stale-request-timeout-secs 7200 --retry-max-attempts 1
fi

export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/cache
unset HCCL_HOST_SOCKET_PORT_RANGE
if [[ ! -s admin.key ]]; then
  (umask 077; openssl rand -hex 24 >admin.key)
fi
export SGLANG_ADMIN_API_KEY=$(cat admin.key)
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

export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-$BASE/cannbot_cache}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$BASE/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$BASE/triton_cache}
export CCACHE_DIR=${CCACHE_DIR:-$BASE/ccache}
export CCACHE_TEMPDIR=${CCACHE_TEMPDIR:-$CCACHE_DIR/tmp}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR" "$CCACHE_TEMPDIR"

# P、D 共用的启动参数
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
  # P2 · Prefill 和 SSD 三级缓存
  export SGLANG_HICACHE_HOST_MEM_BACKEND=acl
  export MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS=true MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=2
  test -s "$PWD/store.json"
  export SGLANG_HOST_IP="$P_HOST" DEEPEP_HCCL_BUFFSIZE=2048
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${P_DISPATCH:-150}
  export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
  role=(--host "$P_HOST" --port "$P_PORT" --disaggregation-mode prefill
      --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" --disable-decode-cuda-graph
      --mem-fraction-static "${P_MEM_FRACTION:-0.87}" --max-running-requests "${P_MAX_RUNNING:-64}"
      --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" --chunked-prefill-size "${P_CHUNK:-32768}"
      --max-prefill-tokens 131072 --load-balance-method round_robin --ep-dispatch-algorithm static
      --enable-hierarchical-cache --hicache-io-backend kernel_ascend --hicache-mem-layout layer_first
      --hicache-ratio 2.0 --hicache-storage-backend mooncake --hicache-storage-backend-extra-config "@$PWD/store.json" --hicache-write-policy write_through
      --hicache-storage-prefetch-policy wait_complete)
else
  # D1 · Decode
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
exec python3 -m sglang.launch_server "${common[@]}" "${role[@]}" "${moe[@]}" "${spec[@]}"
