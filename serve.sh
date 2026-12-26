#!/bin/bash
set -euo pipefail
: "${MODEL:?Set MODEL to the local DeepSeek-V4.1-Flash-1214 checkpoint}"
export PYTHONPATH=$PWD/python
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export OMP_NUM_THREADS=2 MAX_JOBS=32
export PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
exec python -m sglang.launch_server --model-path "$MODEL" --language-model-only --disable-flashinfer-autotune --host 127.0.0.1 --port 35718 \
 --tp-size 8 --ep-size 8 --attention-backend dsv4 --moe-a2a-backend none --moe-runner-backend flashinfer_mxfp4 \
 --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --mem-fraction-static 0.8 \
 --max-running-requests 8 --cuda-graph-bs-decode 1 4 8 --cuda-graph-backend-prefill disabled \
 --context-length 135168 --max-total-tokens 196608 --random-seed 42 --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":4}'
