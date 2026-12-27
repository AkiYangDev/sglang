#!/usr/bin/env bash
set -eu
umask 077
exec >"/out/$TAG.log" 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/lib:$LD_LIBRARY_PATH
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=320 HCCL_CONNECT_TIMEOUT=900 HCCL_EXEC_TIMEOUT=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_CACHE_ROOT=/out/vcache
grep -hE "^(version|innerversion)=" "$ASCEND_HOME_PATH"/aarch64-linux/ascend_toolkit_install.info
exec timeout -k 40s 4500s vllm serve /weights \
 --host 127.0.0.1 --port 30361 --served-model-name dsv41-1214 \
 --data-parallel-size 4 --tensor-parallel-size 1 --enable-expert-parallel \
 --max-model-len 8192 --max-num-batched-tokens 1024 --max-num-seqs 2 \
 --gpu-memory-utilization 0.95 --block-size 128 --quantization deepseek_v4_fp8 \
 --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
 --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --trust-remote-code \
 --enable-prompt-tokens-details --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":3}' \
 --enable-prefix-caching --no-swa-bounded-replay --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]}' \
 --profiler-config '{"profiler":"torch","torch_profiler_dir":"/out/vprof","torch_profiler_with_stack":false,"torch_profiler_record_shapes":true}' \
 --additional-config '{"multistream_overlap_shared_expert":true,"combine_quant_mode":4}'
