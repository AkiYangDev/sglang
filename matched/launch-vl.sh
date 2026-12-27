#!/bin/bash
set -eu
source "$(dirname "$0")/common.sh"
export HF_HUB_OFFLINE=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_VERSION=0.0.dev0+ga29e776ce VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 VLLM_ENGINE_READY_TIMEOUT_S=1800
exec vllm serve "${MODEL_PATH:?Set MODEL_PATH}" --served-model-name dsv41 --host 127.0.0.1 --port 30481 \
 --api-server-count 8 --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel --max-model-len 8192 \
 --max-num-batched-tokens 4096 --max-num-seqs 16 --gpu-memory-utilization 0.875 --block-size 128 \
 --quantization deepseek_v4_fp8 --engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
 --tokenizer-mode deepseek_v41 --trust-remote-code --no-swa-bounded-replay --enforce-eager \
 --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":3}' \
 --additional-config '{"enable_cpu_binding":false,"multistream_overlap_shared_expert":true,"combine_quant_mode":4}' \
 --profiler-config '{"profiler":"torch","torch_profiler_dir":"/out/vl-profile","torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"ignore_frontend":true}'
