#!/usr/bin/env bash
set -eo pipefail

benchmark_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$benchmark_dir/../.." && pwd)
: "${MODEL_PATH:?Set MODEL_PATH to the DeepSeek-V4.1-Flash-1017 checkpoint}"
MODEL_PATH=$(cd -- "$MODEL_PATH" && pwd)
test -r "$MODEL_PATH/config.json"
export MODEL_PATH

if [[ -n ${R3K_CANN_ENV_SCRIPT:-} ]]; then
    source "$R3K_CANN_ENV_SCRIPT"
fi
if [[ -n ${R3K_CANN_HOME:-} ]]; then
    export ASCEND_HOME_PATH="$R3K_CANN_HOME"
    export ASCEND_TOOLKIT_HOME="$R3K_CANN_HOME" BISHENG_HOME="$R3K_CANN_HOME"
    export PATH="$R3K_CANN_HOME/bin:$PATH"
fi
export SGLANG_PATH="$repo"
export PYTHONPATH="$repo/python${R3K_DEPS_DIR:+:$R3K_DEPS_DIR}${PYTHONPATH:+:$PYTHONPATH}"

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-39045}" HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-54100}"
export TASK_QUEUE_ENABLE=2 PER_STREAM_QUEUE=0 CPU_AFFINITY_CONF=0
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_ZERO_OVERHEAD_SCHEDULING=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_DEEPGEMM_PD_OVERLAP=1 SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE=1 SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM=0
export BENCH_AFFINITY=local12
export BENCH_ENGRAM_CONFIG='{"placement":"gpu","lookup":"all_to_all"}'
export PROFILE=1

args=(
    --ep 8 --attn-dp-size 8 --cp 1 --context_length 131072 --chunksize 4096
    --moe-provider deepgemm --force_load_balance --mem-fraction-static 0.88
    --max-total-tokens 262144 --cached_tokens 126976 --non_cached_tokens 4096
    --decode_num_requests 0 --yoco_clip 140
    --engram-config "$BENCH_ENGRAM_CONFIG" --affinity "$BENCH_AFFINITY"
)

cd -- "$benchmark_dir"
if [[ $1 == --check ]]; then
    PROFILE=0 exec "${PYTHON:-python3}" -u ./benchmark.py "${args[@]}" --check
fi
output=${1:?Usage: run.sh ABSOLUTE_OUTPUT_DIR or run.sh --check}
case "$output" in
    /*) ;;
    *) echo 'Use an absolute output directory.' >&2; exit 2 ;;
esac
mkdir -p -- "$output"
if [[ -e $output/metrics.jsonl || -e $output/traces ]]; then
    echo "Results already exist in $output" >&2
    exit 2
fi
mkdir -- "$output/traces"
exec timeout --signal=TERM --kill-after=25s 960s "${PYTHON:-python3}" -u ./benchmark.py "${args[@]}" \
    --tracing_path "$output/traces" --result_jsonl "$output/metrics.jsonl"
