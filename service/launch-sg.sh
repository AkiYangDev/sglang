#!/bin/bash
set -eu
export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=0 SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1 SGLANG_MM_FEATURE_CACHE_MB=0 SGLANG_VLM_CACHE_SIZE_MB=0 SGLANG_VLM_HOST_CACHE_SIZE_MB=0
export SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export DEEPEP_HCCL_BUFFSIZE=800 HCCL_BUFFSIZE=400 HCCL_OP_EXPANSION_MODE=AIV
export SGLANG_TORCH_PROFILER_DIR=/out/sgprofile SGLANG_WARMUP_TIMEOUT=1500
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TASK_QUEUE_ENABLE=1 STREAMS_PER_DEVICE=32 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_CONNECT_TIMEOUT=600 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
: "${SGLANG_ADMIN_API_KEY:?Set the same ephemeral admin key in the server and profiling client.}"
export RAYON_NUM_THREADS=8 TASK_QUEUE_ENABLE=1
exec python3 -Bu -m sglang.launch_server --model-path "${MODEL_PATH:?Set MODEL_PATH}" --served-model-name dsv41 --device npu --tp-size 8 --ep-size 8 --attn-dp-size 8 --enable-dp-lm-head \
 --attention-backend dsv4 --page-size 128 --enable-multimodal --mm-preprocess-cache-size-mb 0 --mm-io-worker-num 8 --mm-attention-backend ascend_attn --image-processor-backend auto \
 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
 --context-length 8192 --chunked-prefill-size 32768 --max-running-requests 128 --watchdog-timeout 1800 --enable-cache-report --disable-radix-cache \
 --mem-fraction-static 0.875 --max-total-tokens 24576 --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
 --host 127.0.0.1 --port 30481 --dist-init-addr 127.0.0.1:15567
