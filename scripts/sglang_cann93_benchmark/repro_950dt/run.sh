#!/usr/bin/env bash
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bench=$(dirname -- "$here")
repo=$(cd -- "$bench/../.." && pwd)
: "${MODEL_PATH:?set MODEL_PATH to DeepSeek-V4.1-Flash-1017}"
: "${P8_CPU_LAYOUT:?set eight local 12-CPU ranges in logical NPU order}"
: "${ASCEND_HOME_PATH:?source the CANN 9.3 set_env.sh first}"
MODEL_PATH=$(realpath -- "$MODEL_PATH")
export MODEL_PATH P8_CPU_LAYOUT
export SGLANG_PATH="$repo"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
deps=$(realpath "${REPRO_DEPS:-$bench/.work-cann930/repro-deps}")
work=$(realpath -m "${REPRO_WORK_DIR:-$bench/.work-cann930/repro-runs}")
export PYTHONPATH="$deps/deepgemm:$deps/qli:$repo/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_NPU_MXFP8_Q_OUT_LIBRARY="$deps/mxfp8/sgl_ascend_mxfp8.so"
shopt -s nullglob
vendor_extensions=("$deps/deepgemm"/deep_gemm/_C*.so)
if [[ ! -r $MODEL_PATH/config.json || ! -r $SGLANG_NPU_MXFP8_Q_OUT_LIBRARY ]] ||
   (( ${#vendor_extensions[@]} == 0 )); then
    echo "Check MODEL_PATH and run $here/build_deps.sh in the target CANN environment." >&2
    exit 2
fi
sha256sum --check --status <<EOF
264c853de8c2a933abc4da5fbd2240165343a04cb0f881cbe034df63b35e97cb  $deps/qli/sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
d2b618d6f206cc0c2843bada7f05c7f288d60bac907b0e8b95ab478dca95a275  $here/ep8-reader-ring.json
EOF

export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-39045}" HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-54100}"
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

check=false
if [[ ${1:-} == --check ]]; then
    check=true
    shift
fi
points=(2048 4096 8192 16384 32768)
if (( $# )); then points=("$@"); fi
for chunk in "${points[@]}"; do
    case "$chunk" in
        2048|4096|8192|16384|32768) ;;
        *) echo "Unexpected chunk $chunk" >&2; exit 2 ;;
    esac
done

cd -- "$bench"
sha256sum --check "$here/benchmark.sha256"
python3 - "$repo" "$deps" <<'PY'
import importlib.util
import os
import sys
from pathlib import Path

repo, deps = map(Path, sys.argv[1:])
for name, root in (("sglang", repo), ("deep_gemm", deps / "deepgemm"),
                   ("sgl_kernel_npu", deps / "qli")):
    origin = Path(importlib.util.find_spec(name).origin)
    if not origin.absolute().is_relative_to(root):
        raise SystemExit(f"{name} resolved to {origin}, expected under {root}")
devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
if len(devices) != 8 or len(set(devices)) != 8:
    raise SystemExit("Expected eight distinct visible Ascend devices")
allowed = os.sched_getaffinity(0)
groups = os.environ["P8_CPU_LAYOUT"].split(";")
used = set()
if len(groups) != 8:
    raise SystemExit("P8_CPU_LAYOUT must contain eight CPU ranges")
for group in groups:
    first, last = map(int, group.split("-"))
    cores = set(range(first, last + 1))
    if len(cores) != 12 or not cores <= allowed or used & cores:
        raise SystemExit(f"Invalid, overlapping or unavailable CPU range {group}")
    used.update(cores)
PY

args=(--ep 8 --attn-dp-size 8 --cp 1
      --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096
      --decode_num_requests 0 --num_requests 128 --warmup_steps 5 --measure_steps 10
      --moe-provider deepgemm --force_load_balance --ep-num-redundant-experts 32 --no-enable-eplb
      --mem-fraction-static 0.87 --max-total-tokens 196608 --yoco_clip 140 --affinity local12
      --engram-config '{"placement":"gpu","lookup":"all_to_all"}')
if ! $check; then
    run=$(mktemp -d "$work/run.XXXXXX")
    printf 'Results: %s\n' "$run"
fi
for chunk in "${points[@]}"; do
    if $check; then
        python3 -u benchmark.py "${args[@]}" --chunksize "$chunk" --check \
            -- --init-expert-location "$here/ep8-reader-ring.json"
        continue
    fi
    point="$run/$chunk"
    mkdir -p "$point"
    command=(python3 -u benchmark.py "${args[@]}" --chunksize "$chunk"
             --run-dir "$point/raw" --tracing_path "$point/traces" --result_jsonl "$point/result.jsonl"
             -- --init-expert-location "$here/ep8-reader-ring.json")
    printf '%q ' "${command[@]}" >"$point/command.sh"
    printf '\n' >>"$point/command.sh"
    printf 'Running chunk %s\n' "$chunk"
    rc=0
    "${command[@]}" 2>&1 | tee "$point/terminal.log" || rc=$?
    printf '%s\n' "$rc" >"$point/exit"
    (( rc == 0 )) || exit "$rc"
done
