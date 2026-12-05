#!/usr/bin/env bash
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bench=$(dirname -- "$here")
repo=$(cd -- "$bench/../.." && pwd)

check_only=false
profile=false
profile_memory=false
profile_ranks=
while (( $# )); do
    case "$1" in
        --check) check_only=true ;;
        --profile) profile=true ;;
        --profile-memory)
            profile=true
            profile_memory=true
            ;;
        --profile-ranks)
            profile_ranks=${2:-}
            if [[ ! $profile_ranks =~ ^(all|[0-7](,[0-7])*)$ ]]; then
                echo 'Use --profile-ranks all or comma-separated DP ranks from 0 to 7.' >&2
                exit 2
            fi
            shift
            ;;
        *) break ;;
    esac
    shift
done
if [[ $profile == true && $# != 1 ]]; then
    echo 'Choose one chunk for profiling, for example: run.sh --profile 8192.' >&2
    exit 2
fi
if [[ $profile == false && -n $profile_ranks ]]; then
    echo '--profile-ranks requires --profile or --profile-memory.' >&2
    exit 2
fi
chunks=(2048 4096 8192 16384 32768)
if (( $# )); then
    chunks=("$@")
fi
declare -A seen_chunks
for chunk in "${chunks[@]}"; do
    case "$chunk" in
        2048|4096|8192|16384|32768) ;;
        *) printf 'Unexpected chunk %s. Choose 2048, 4096, 8192, 16384, or 32768.\n' "$chunk" >&2; exit 2 ;;
    esac
    if [[ ${seen_chunks[$chunk]:-} ]]; then
        printf 'Chunk %s was supplied twice. Each value uses its own result directory.\n' "$chunk" >&2
        exit 2
    fi
    seen_chunks[$chunk]=1
done

requests_per_rank=128
profile_args=()
if [[ $profile == true ]]; then
    # Keep the profile after the 5+10 timing window. A 32K chunk needs eight
    # requests per rank; 160 requests leave two profile steps and three drain steps.
    if [[ ${chunks[0]} == 32768 ]]; then
        requests_per_rank=160
    fi
    profile_args=(--profile --profile-steps 2 --profile-ranks "${profile_ranks:-all}"
                  --profile-activities CPU NPU --profiler-level level1
                  --no-profile-lite --no-profile-npu-only
                  --no-profile-with-stack --no-profile-record-shapes)
    if [[ $profile_memory == true ]]; then
        profile_args+=(--profile_memory)
    fi
fi

: "${MODEL_PATH:?set MODEL_PATH to DeepSeek-V4.1-Flash-1017}"
: "${P8_CPU_LAYOUT:?set eight local 12-CPU ranges in logical NPU order}"
: "${ASCEND_HOME_PATH:?source the CANN 9.3 set_env.sh first}"
MODEL_PATH=$(realpath -- "$MODEL_PATH")
export MODEL_PATH P8_CPU_LAYOUT
export SGLANG_PATH="$repo"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
deps=$(realpath -m "${REPRO_DEPS:-$bench/.work-cann930/repro-deps}")
work=$(realpath -m "${REPRO_WORK_DIR:-$bench/.work-cann930/repro-runs}")
export PYTHONPATH="$deps/deepgemm:$deps/qli:$repo/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_NPU_MXFP8_Q_OUT_LIBRARY="$deps/mxfp8/sgl_ascend_mxfp8.so"
shopt -s nullglob
vendor_extensions=("$deps/deepgemm"/deep_gemm/_C*.so)
if [[ ! -r $MODEL_PATH/config.json ]]; then
    printf 'Missing model config: %s/config.json\n' "$MODEL_PATH" >&2
    exit 2
fi
if [[ ! -r $SGLANG_NPU_MXFP8_Q_OUT_LIBRARY ]] || (( ${#vendor_extensions[@]} == 0 )); then
    printf 'Missing compiled dependencies under %s. Run %s/build_deps.sh first.\n' "$deps" "$here" >&2
    exit 2
fi
sha256sum --check <<EOF
264c853de8c2a933abc4da5fbd2240165343a04cb0f881cbe034df63b35e97cb  $deps/qli/sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
d2b618d6f206cc0c2843bada7f05c7f288d60bac907b0e8b95ab478dca95a275  $here/ep8-reader-ring.json
EOF

export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-39045}" HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-54100}"
# Keep the device execution settings common to all measured chunk sizes.
export TASK_QUEUE_ENABLE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_NPU_USE_MULTI_STREAM=0
export SGLANG_MHC_IMPL=cann_ops_transformers_cann920_v2
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
export SGLANG_NPU_TAIL_BLOCK_GRAPH_PROBE=1 SGLANG_NPU_TAIL_READER_REPLAY_PLAN=1
export SGLANG_NPU_PREFILL_MOE_ALLTOALLV_MIN_ROWS=65536
export SGLANG_NPU_NATIVE_PREFILL_MOE_TILE_ROWS=8192 SGLANG_NPU_PREFILL_MOE_DEEPGEMM_TILE_ROWS=8192
export SGLANG_NPU_PREFILL_MOE_CANN_FUSED_TILES=0 SGLANG_NPU_PREFILL_MOE_DEEPGEMM_SHARED_EXPERT=1
export SGLANG_NPU_DSV41_PREFILL_SOURCE_STREAM=0 SGLANG_NPU_DSV41_PREFILL_QKV_GRAPH=1
export SGLANG_NPU_DEEPGEMM_MATCH_CANN_QUANT=1 SGLANG_NPU_MEGAGATE_LATE_ROUTED_SCALE=1
export SGLANG_NPU_DSV41_PREFILL_PROJECTION_WORKSPACE=1
# The scheduler must wait for forward consumers before reusing staged buffers.
export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
export SGLANG_NPU_PREFILL_MOE_DISTINCT_SHARED_INPUT=1 SGLANG_NPU_PREFILL_MOE_DEEPGEMM_DOUBLE_BUFFER=1
export PROFILE=0
export DG_JIT_CACHE_DIR="$work/cache/deepgemm" TILELANG_CACHE_DIR="$work/cache/tilelang"
export CANNBOTDSL_CACHE_DIR="$work/cache/cannbotdsl" TORCH_EXTENSIONS_DIR="$work/cache/torch"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export WORK_DIR="$work/native-bootstrap"
unset BENCH_BISHENG_ENV_JSON
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
if [[ -z ${BENCH_BISHENG_CCC_OVERRIDE:-} && -d /usr/include/c++/11 && -d /usr/include/aarch64-linux-gnu/c++/11 ]]; then
    export BENCH_BISHENG_CCC_OVERRIDE='# -nostdinc++ -isystem/usr/include/c++/11 -isystem/usr/include/aarch64-linux-gnu/c++/11'
fi

cd -- "$bench"
sha256sum --check "$here/benchmark.sha256"
python3 "$here/check_env.py" "$repo" "$deps"

# Only --chunksize and the output paths vary across measured points.
args=(--ep 8 --attn-dp-size 8 --cp 1
      --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096
      --decode_num_requests 0 --num_requests "$requests_per_rank" --warmup_steps 5 --measure_steps 10
      --moe-provider deepgemm --force_load_balance --ep-num-redundant-experts 32 --no-enable-eplb
      --mem-fraction-static 0.87 --max-total-tokens 196608 --yoco_clip 140 --affinity local12
      --engram-config '{"placement":"gpu","lookup":"all_to_all"}')
expert_layout=(-- --init-expert-location "$here/ep8-reader-ring.json")
if [[ $check_only == false ]]; then
    run_prefix=run
    if [[ $profile == true ]]; then
        run_prefix=profile
    fi
    run=$(mktemp -d "$work/$run_prefix.XXXXXX")
    printf 'Results: %s\n' "$run"
fi
for chunk in "${chunks[@]}"; do
    if [[ $check_only == true ]]; then
        python3 -u benchmark.py "${args[@]}" --chunksize "$chunk" "${profile_args[@]}" --check \
            "${expert_layout[@]}"
        continue
    fi
    point="$run/$chunk"
    mkdir -p "$point"
    command=(python3 -u benchmark.py "${args[@]}" --chunksize "$chunk" "${profile_args[@]}"
             --run-dir "$point/raw" --tracing_path "$point/traces" --result_jsonl "$point/result.jsonl"
             "${expert_layout[@]}")
    printf '%q ' "${command[@]}" >"$point/command.sh"
    printf '\n' >>"$point/command.sh"
    printf 'Running chunk %s\n' "$chunk"
    rc=0
    "${command[@]}" 2>&1 | tee "$point/terminal.log" || rc=$?
    printf '%s\n' "$rc" >"$point/exit"
    (( rc == 0 )) || exit "$rc"
done
