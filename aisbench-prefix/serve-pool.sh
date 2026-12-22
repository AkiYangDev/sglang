#!/usr/bin/env bash
set -eo pipefail
role=$1
: "${P_HOST:?set P_HOST}" "${D_HOST:?set D_HOST}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE HCCL_DETERMINISTIC
if [[ $role = router ]];then
 exec sgl-router --model-id dsv4 --no-tokenizer --worker-urls http://$P_HOST:32151 http://$D_HOST:32152 --host 127.0.0.1 --port 32153 --request-timeout-secs 1800 --retry-max-attempts 1
fi
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
lib=$(python3 -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("mooncake").origin).parent.parent)')
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$lib/memfabric_hybrid/lib:$lib/mooncake:$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PWD/cache TRITON_CACHE_DIR=$PWD/cache/triton TORCH_EXTENSIONS_DIR=$PWD/cache/torch CANNBOTDSL_CACHE_DIR=$PWD/cache/cannbot
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR"
export HCCL_SOCKET_IFNAME="${NET_IF:?set NET_IF}" GLOO_SOCKET_IFNAME="$NET_IF"
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900 HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1 OMP_NUM_THREADS=2
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1 SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1 SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0 FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1 SGLANG_NPU_DIRECT_DSPARK_SPARSE=1 SGL_IDLE_COALESCE_MS=0
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1 MF_DEVICE_URMA_ENABLE_UBOE=1 MF_HYBM_USE_VMM_SEGMENT=1 MF_LOG_LEVEL=2
export MF_PROTOCOL=device_urma MF_TRANSFER_TIMEOUT=10000 MC_USE_TENT=1 MC_TENT_CONF=$PWD/tent.json
if [[ $role = prefill ]];then
 ip=$P_HOST; tails=32; frac=0.84
 export SGLANG_HICACHE_HOST_MEM_BACKEND=acl
 export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=$(mktemp -d /dev/shm/pdl3.XXXXXX)
 echo "$SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR" >pool.storage
 export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
 export HCCL_BUFFSIZE=128
 extra=(--port 32151 --disaggregation-bootstrap-port 32155 --max-running-requests 96 --max-total-tokens 3932160
  --chunked-prefill-size 131072 --max-prefill-tokens 131072 --prefill-max-requests 1 --pp-max-micro-batch-size 2
  --enable-encoder-swa-bounded-replay --enable-hierarchical-cache --hicache-ratio 1.5
  --hicache-io-backend kernel_ascend --hicache-mem-layout page_first --hicache-write-policy write_through
  --hicache-storage-backend file --hicache-storage-prefetch-policy wait_complete
  --engram-config '{"placement":"cpu","pool":{"store_url":"tcp://127.0.0.1:18626"}}'
  --enable-prefill-delayer --prefill-delayer-max-delay-passes 96 --disable-decode-cuda-graph
  --ep-num-redundant-experts 8 --eplb-rebalance-num-iterations 64 --expert-distribution-recorder-buffer-size 64 --expert-balancedness-report-mode server_log --eplb-min-rebalancing-utilization-threshold 0.89
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}')
elif [[ $role = decode ]];then
 ip=$D_HOST; tails=0; frac=0.91
 export SGLANG_NPU_DSV41_VERIFY_OVERLAP=1 SGLANG_NPU_DSV41_DP_FOLD_ACCEPT=1
 export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
 export HCCL_BUFFSIZE=400 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200
 extra=(--port 32152 --stream-interval 16 --max-running-requests 256 --max-total-tokens 4587520 --chunked-prefill-size -1
  --cuda-graph-bs-decode 1 2 4 8 12 16 20 24 28 32
  --ep-num-redundant-experts 16 --eplb-rebalance-num-iterations 2048 --expert-distribution-recorder-buffer-size 1000 --eplb-rebalance-layers-per-chunk 1
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op","fused_op_max_tokens_per_rank":192}')
else exit 2;fi
export SGLANG_HOST_IP=$ip MOONCAKE_LOCAL_HOSTNAME=$ip
cat >tent.json <<EOF
{"metadata_type":"p2p","rpc_server_hostname":"$ip","rpc_server_port":0,"log_level":"info","transports":{"memfabric":{"enable":true},"ascend_direct":{"enable":false},"rdma":{"enable":false},"tcp":{"enable":false},"shm":{"enable":false},"gds":{"enable":false},"hp_tcp":{"enable":false},"fabric":{"enable":false},"mnnvl":{"enable":false},"nvlink":{"enable":false}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}
EOF
ulimit -c 0
exec python3 -m sglang.launch_server --model-path /weights --served-model-name dsv4 --host "$ip" \
 --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake --nccl-port 32157 \
 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --tokenizer-worker-num 8 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --load-balance-method round_robin --swa-prefix-tails "$tails" --context-length 139264 --mem-fraction-static "$frac" --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --enable-eplb --ep-dispatch-algorithm dynamic \
 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --enable-decoder-swa-bounded-replay \
 --speculative-algorithm DSPARK --speculative-moe-ascend-ops-config '{"decode":"low_latency"}' \
 --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5 \
 --watchdog-timeout 1800 --skip-server-warmup "${extra[@]}"
