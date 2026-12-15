#!/bin/bash
# Issue 13 · DeepSeek-V4.1-Flash-1017 · 1P1D · 96 Prefill + SSD，97 Decode + Router
# 每机 8 卡，TP8 / DP8 / EP8，DSPARK，Mooncake 传 KV，P 端 HiCache 回读 SSD
# 两边运行 bash serve_pd.sh，97 再开一个窗口运行 bash serve_pd.sh router
set -eo pipefail
cd "$(dirname "$0")"

# ===== Model & Network =====
export MODEL_PATH=${MODEL_PATH:-/home/weight/DeepSeek-V4.1-Flash-1017}
export P_HOST=192.168.45.96
export D_HOST=192.168.45.97
export NIC_IFNAME=enp34s0f1
export P_PORT=31151 D_PORT=31152 ROUTER_PORT=31153 BOOTSTRAP_PORT=31155
export BASE=$PWD TRANSFER=mooncake HCCL_DETERMINISTIC=strict
CONTEXT_LEN=139264
SSD_ROOT=${SSD_ROOT:-$PWD}
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
LOCAL_IPS=" $(hostname -I) "
case "${1:-auto}" in
  auto)
    if [[ "$LOCAL_IPS" == *" $P_HOST "* ]]; then ROLE=prefill
    elif [[ "$LOCAL_IPS" == *" $D_HOST "* ]]; then ROLE=decode
    else echo "Check network: $LOCAL_IPS" >&2; exit 1; fi ;;
  router) [[ "$LOCAL_IPS" == *" $D_HOST "* ]] || exit 1; ROLE=router ;;
  *) echo 'Usage: bash serve_pd.sh [router]' >&2; exit 2 ;;
esac

# ===== Environment =====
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

# ===== Launch Router (97) =====
if [[ $ROLE == router ]]; then
  for addr in "$P_HOST:$P_PORT" "$D_HOST:$D_PORT"; do
    code=$(curl -sS -o /dev/null --max-time 5 -w '%{http_code}' "http://$addr/ready") || code=000
    echo "$addr HTTP $code"
    if [[ $code != 200 ]]; then echo "Wait for P and D, then retry router."; exit 1; fi
  done
  exec > >(tee router.log) 2>&1
  exec sgl-router --model-id dsv4 --no-tokenizer \
      --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
      --host 127.0.0.1 --port "$ROUTER_PORT" \
      --request-timeout-secs 3600 --stream-idle-timeout-secs 3600 \
      --stale-request-timeout-secs 7200 --retry-max-attempts 1
fi

test -s "$MODEL_PATH/config.json" || { echo "Missing $MODEL_PATH/config.json"; exit 1; }
exec 8>.service.lock
flock -n 8 || { echo "Already running in $PWD"; exit 1; }
python3 - "$ROLE" <<'PY'
import socket, sys
for port in ([31482,31483,31151,31155] if sys.argv[1]=='prefill' else [31152,31153]):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(('',port))
PY
exec > >(tee "$ROLE.log") 2>&1
python3 -c 'import sglang; print("SGLang:", sglang.__file__, flush=True)'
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


# ===== Mooncake · 每台机器生成自己的传输配置，只有 P 写 Store 配置 =====
if [[ $ROLE == prefill ]]; then
  export MOONCAKE_LOCAL_HOSTNAME="$P_HOST"
  L3_DIR=$(mktemp -d "$SSD_ROOT/ssd.XXXXXXXX")
else
  export MOONCAKE_LOCAL_HOSTNAME="$D_HOST"
  L3_DIR=''
  if [[ -f prepare.py ]]; then python3 prepare.py; fi
fi
export L3_DIR
for key in P_HOST D_HOST NIC_IFNAME MODEL_PATH L3_DIR; do
  printf 'export %s=%q\n' "$key" "${!key}"
done >local.env

python3 - "$ROLE" <<'PY'
import json, os, sys
from pathlib import Path
is_p = sys.argv[1] == "prefill"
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

# ===== Launch Prefill (96) =====
if [[ $ROLE == prefill ]]; then
  export SGLANG_HICACHE_HOST_MEM_BACKEND=acl
  export MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS=true MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=2
  test -s "$PWD/store.json"
  export SGLANG_HOST_IP="$P_HOST" DEEPEP_HCCL_BUFFSIZE=2048
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${P_DISPATCH:-150}
  export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1

  # Master 跟随本次 P 进程退出。新目录保留上次的 SSD 数据。
  mooncake_master --rpc_address=127.0.0.1 --rpc_port=31482 \
    --metrics_host=127.0.0.1 --metrics_port=31483 --enable_offload=true \
    --offload_on_evict=true --eviction_high_watermark_ratio=0.000001 \
    --eviction_ratio=1 --offloading_queue_limit=300000 --default_kv_lease_ttl=5000 >master.log 2>&1 &
  master=$!
  trap 'kill -TERM "$master" 2>/dev/null || true; wait "$master" 2>/dev/null || true' EXIT
  for i in {1..60}; do
    kill -0 "$master" 2>/dev/null || { tail -20 master.log; exit 1; }
    metrics=$(curl -fs --max-time 2 http://127.0.0.1:31483/metrics) || metrics=''
    if [[ $metrics == *master_key_count* ]]; then break; fi
    sleep 1
  done
  [[ $metrics == *master_key_count* ]] || { echo "Check master.log"; exit 1; }
  echo "Launching Prefill on $P_HOST:$P_PORT, SSD=$L3_DIR"
  python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name dsv4 \
    --context-length "$CONTEXT_LEN" \
    --page-size 128 \
    --trust-remote-code \
    --device npu \
    --attention-backend dsv4 \
    --enable-dp-lm-head \
    --watchdog-timeout 9000 \
    --kv-cache-dtype auto \
    --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
    --reasoning-parser deepseek-v4 \
    --language-model-only \
    --disaggregation-transfer-backend "$TRANSFER" \
    --tp-size 8 \
    --attn-dp-size 8 \
    --nccl-port 31157 \
    --base-gpu-id 0 \
    --max-total-tokens 524288 \
    --enable-metrics \
    --enable-cache-report \
    --disable-prefill-cuda-graph \
    --host "$P_HOST" \
    --port "$P_PORT" \
    --disaggregation-mode prefill \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --disable-decode-cuda-graph \
    --mem-fraction-static "${P_MEM_FRACTION:-0.87}" \
    --max-running-requests "${P_MAX_RUNNING:-64}" \
    --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" \
    --chunked-prefill-size "${P_CHUNK:-32768}" \
    --max-prefill-tokens 131072 \
    --load-balance-method round_robin \
    --ep-dispatch-algorithm static \
    --enable-hierarchical-cache \
    --hicache-io-backend kernel_ascend \
    --hicache-mem-layout layer_first \
    --hicache-ratio 2.0 \
    --hicache-storage-backend mooncake \
    --hicache-storage-backend-extra-config "@$PWD/store.json" \
    --hicache-write-policy write_through \
    --hicache-storage-prefetch-policy wait_complete \
    --ep-size 8 \
    --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --speculative-algorithm DSPARK \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 6 \
    --speculative-dspark-block-size 5
  exit 0
fi

# ===== Launch Decode (97) =====
if [[ $ROLE == decode ]]; then
  export SGLANG_HOST_IP="$D_HOST" DEEPEP_HCCL_BUFFSIZE=1800
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${D_DISPATCH:-150}
  export SGLANG_NPU_USE_MULTI_STREAM=1

  echo "Launching Decode on $D_HOST:$D_PORT"
  python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name dsv4 \
    --context-length "$CONTEXT_LEN" \
    --page-size 128 \
    --trust-remote-code \
    --device npu \
    --attention-backend dsv4 \
    --enable-dp-lm-head \
    --watchdog-timeout 9000 \
    --kv-cache-dtype auto \
    --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
    --reasoning-parser deepseek-v4 \
    --language-model-only \
    --disaggregation-transfer-backend "$TRANSFER" \
    --tp-size 8 \
    --attn-dp-size 8 \
    --nccl-port 31157 \
    --base-gpu-id 0 \
    --max-total-tokens 524288 \
    --enable-metrics \
    --enable-cache-report \
    --disable-prefill-cuda-graph \
    --host "$D_HOST" \
    --port "$D_PORT" \
    --disaggregation-mode decode \
    --disable-radix-cache \
    --prefill-max-requests 1 \
    --chunked-prefill-size -1 \
    --mem-fraction-static "${D_MEM_FRACTION:-0.84}" \
    --max-running-requests "${D_MAX_RUNNING:-64}" \
    --cuda-graph-bs-decode 1 2 4 6 8 12 \
    --ep-size 8 \
    --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --speculative-algorithm DSPARK \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 6 \
    --speculative-dspark-block-size 5
fi
