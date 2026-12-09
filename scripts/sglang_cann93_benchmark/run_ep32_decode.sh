#!/usr/bin/env bash
# Run from the prepared CANN 9.3 environment on each of the four hosts.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[1-9][0-9]*$ || ! $2 =~ ^(c1-on|c1-score|c1-off)$ ]]; then
  echo "Usage: bash $0 BATCH_PER_DP c1-on|c1-score|c1-off" >&2
  exit 2
fi
b=$1
mode=$2
: "${NODE_RANK:?Set NODE_RANK to this host index, 0 through 3}"
: "${MASTER_ADDR:?Set MASTER_ADDR to the address of rank zero}"
: "${MODEL_PATH:?Set MODEL_PATH to the V4.1-Flash checkpoint}"
: "${RESULT_ROOT:?Set RESULT_ROOT to a directory shared by all four nodes}"
: "${RUN_ID:?Set the same fresh RUN_ID on all four nodes}"
: "${P8_CPU_LAYOUT:?Set the local CPU ranges in device order on this host}"
[[ $NODE_RANK =~ ^[0-3]$ ]] || { echo "Invalid NODE_RANK: $NODE_RANK" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
export PYTHONPATH="$repo/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 CPU_AFFINITY_CONF=2
export HCCL_HOST_SOCKET_PORT_RANGE=auto DEEPEP_HCCL_BUFFSIZE=1500
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$(( b * 4 > 128 ? b * 4 : 128 ))
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=0 SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1
export SGLANG_DSV4_FP4_EXPERTS=1 SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
export SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=128
export SGLANG_OPT_USE_FUSED_HASH_TOPK=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES=0
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
export SGLANG_NPU_DSV41_MQSMLA=0 SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_FP8_WO_A_GEMM=0
export SGLANG_NPU_V41F_QKV_LORA=1 SGLANG_NPU_V41F_WV_O_PROJ=1
export SGLANG_NPU_DSV41_FUSED_WINDOW_LAYOUT=1 SGLANG_NPU_DSV41_FUSED_ATTN_META=1
export SGLANG_NPU_DSV41_SPLIT_DSA_PROJECTION=1 SGLANG_NPU_DSV41_FUSED_DECODE_INDEX_Q=1
export SGLANG_NPU_DSV41_C2_DEEPGEMM_INDEXER=1 SGLANG_NPU_DSV41_C1_FORCE_TRITON_RESTORE=0
case "$mode" in
  c1-off)   score=0; pages=0 ;;
  c1-score) score=1; pages=0 ;;
  c1-on)    score=1; pages=1 ;;
esac
export SGLANG_NPU_DSV41_C1_DEEPGEMM_INDEXER=$score
export SGLANG_NPU_DSV41_C1_PAGED_CANDIDATES=$pages
export SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF=1 SGLANG_NPU_DSV41_DECODE_FUSED_SINKHORN=1
export SGLANG_NPU_DSV41_DECODE_POSTOPS=1 SGLANG_NPU_DSPARK_FUSED_V41F=1
export SGLANG_NPU_DSPARK_BF16_WO_A=1 SGLANG_NPU_DSPARK_SWA_528B=1 SGLANG_NPU_DSPARK_MEGA_MHC=1
export SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL=cann_recipes_infer_cann920
export SGLANG_NPU_DSV41_DIRECT_SWA_RING=1 SGLANG_NPU_DSV41_DRAFT_DIRECT_SWA_SLOTS=1
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
export SGLANG_NPU_DSV41_VERIFY_METADATA_OUT_OF_GRAPH=1 SGLANG_OPT_DSV41_TARGET_METADATA_EARLY=1
export SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE=1 SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED=1
export SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT=1 SGLANG_NPU_DSV41_FUSED_COMMIT_KV=1
export SGLANG_NPU_DSV41_DRAFT_SHARE_COMMIT_ROPE=1 SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH=1
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD
printf 'commit=%s rank=%s mode=%s bs=%s\n' "$(git -C "$repo" rev-parse HEAD)" "$NODE_RANK" "$mode" "$b"
exec python3 -m sglang.benchmark.offline_throughput steady-decode \
  --model-path "$MODEL_PATH" --language-model-only --trust-remote-code \
  --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' \
  --device npu --attention-backend dsv4 --page-size 128 \
  --nnodes 4 --node-rank "$NODE_RANK" --dist-init-addr "${MASTER_ADDR}:${DIST_PORT:-5567}" \
  --tp-size 32 --attn-dp-size 32 --ep-size 32 --enable-dp-lm-head \
  --ep-num-redundant-experts "32" \
  --speculative-algorithm DSPARK --speculative-draft-model-path "$MODEL_PATH" \
  --speculative-dspark-block-size 3 --speculative-num-draft-tokens 4 \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-bs-decode 1 "$b" \
  --chunked-prefill-size 32768 --max-prefill-tokens 32768 \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.81}" \
  --input-len "${INPUT_LEN:-131072}" --suffix-len "${SUFFIX_LEN:-4096}" \
  --decode-batch-size-per-dp "$b" --warmup-steps 50 --measure-steps 60 \
  --assumed-acceptance 0.75 \
  --moe-a2a-backend ascend_ops \
  --speculative-moe-a2a-backend ascend_ops \
  --expert-distribution-recorder-buffer-size 1000 \
  --max-running-requests "$(( 32 * (b + 1) ))" \
  --min-free-slots-delay 1 \
  --eplb-rebalance-num-iterations 4000 --eplb-min-rebalancing-utilization-threshold 0.88 \
  --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' \
  --speculative-moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' \
  --ep-dispatch-algorithm static \
  --run-dir "$RESULT_ROOT/$RUN_ID/$mode/bs$b" \
  --engram-config '{"placement":"cpu"}' \
  --bench-extra-decode-steps 64 \
  --enable-encoder-swa-bounded-replay \
  --bench-profile-dp-rank 0 --bench-profile-steps "${PROFILE_STEPS:-0}"
