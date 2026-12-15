#!/usr/bin/env bash
# 在已准备 CANN 9.3、PyTorch NPU、DeepGEMM 和 SGLang 运行依赖的 ARM64 环境中执行。
set -eo pipefail
source /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh
if [[ -z "$SGLANG_PATH" ]]; then
    export SGLANG_PATH=$(mktemp -d "$PWD/sglang-fd5cd0a-XXXXXX")
    gh api repos/randgun/sglang/tarball/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769 | tar -xz --strip-components=1 -C "$SGLANG_PATH"
fi
export SGLANG_PATH
export MODEL_PATH=${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1214}
root=${BENCH_ROOT:-$PWD/results-1214}
mkdir -p "$root"
root=$(realpath "$root")
SGLANG_PATH=$(realpath "$SGLANG_PATH")
MODEL_PATH=$(realpath "$MODEL_PATH")
test -s "$MODEL_PATH/config.json"
test -s "$MODEL_PATH/model.safetensors.index.json"
test -f "$SGLANG_PATH/scripts/sglang_cann93_benchmark/run_sweep.sh"
# 仅在输出目录准备本次使用的 CANN 9.3.0-beta.1 编译环境，保留系统安装。
if [[ -z "$CANN_SDK_VIEW" ]]; then
    cann=/usr/local/Ascend/cann-9.3.0-beta.1
    test -x "$cann/bin/bisheng"
    CANN_SDK_VIEW=$(mktemp -d "$root/sdk-XXXXXX")
    mkdir "$CANN_SDK_VIEW/bin"
    for f in "$cann"/*; do
        case "${f##*/}" in bin|version.cfg) continue;; esac
        ln -s "$f" "$CANN_SDK_VIEW/"
    done
    for f in "$cann"/bin/*; do
        [[ ${f##*/} == bisheng ]] || ln -s "$f" "$CANN_SDK_VIEW/bin/"
    done
    printf '%s\n' version=9.3.0 > "$CANN_SDK_VIEW/version.cfg"
    cat > "$CANN_SDK_VIEW/bin/bisheng" <<'COMPILER'
#!/bin/bash
unset CPATH
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11
exec /usr/local/Ascend/cann-9.3.0-beta.1/bin/bisheng "$@"
COMPILER
    chmod +x "$CANN_SDK_VIEW/bin/bisheng"
fi
parent() {
    python3 -c 'import importlib.util, pathlib, sys
s=importlib.util.find_spec(sys.argv[1])
if s is None or not s.origin: raise SystemExit("Set the package parent directory for "+sys.argv[1])
print(pathlib.Path(s.origin).resolve().parents[1])' "$1"
}
NPU_RUNTIME=${NPU_RUNTIME:-$(parent sgl_kernel_npu)}
MEGAMOE_VENDOR_PATH=${MEGAMOE_VENDOR_PATH:-$(parent deep_gemm)}
TILE_KERNELS=${TILE_KERNELS:-$(parent tile_kernels)}
VENDOR_SITE=${VENDOR_SITE:-$(parent flash_mla)}
act=${ACTION:-run}
out=$(mktemp -d "$root/chunk-4096-XXXXXX")
echo "Output $out"
trap 'echo $? > "$out/rc"' EXIT
exec > >(tee "$out/terminal.log") 2>&1
export WORK_DIR=$root/work CANNBOTDSL_CACHE_DIR=$root/cannbot_cache DG_JIT_CACHE_DIR=$root/dg_cache
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libstdc++.so.6
export CANN_RUNTIME_HOME=/usr/local/Ascend/cann-9.3.0-beta.1 CANN_TOOLKIT_ENV=/dev/null
export ASCEND_HOME_PATH="$CANN_SDK_VIEW" ASCEND_TOOLKIT_HOME="$CANN_SDK_VIEW" BISHENG_HOME="$CANN_SDK_VIEW"
export PATH=$BISHENG_HOME/bin:$PATH
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export MEGAMOE_VENDOR_PATH
export PYTHONPATH="$SGLANG_PATH/python:$NPU_RUNTIME:$MEGAMOE_VENDOR_PATH:$TILE_KERNELS:$VENDOR_SITE:${PYTHONPATH:-}"
export CPATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11
export CPLUS_INCLUDE_PATH=$CPATH HCCL_CONNECT_TIMEOUT=600
export TASK_QUEUE_ENABLE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=39045 HCCL_IF_BASE_PORT=54100
export PER_STREAM_QUEUE=0 CPU_AFFINITY_CONF=0
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_ZERO_OVERHEAD_SCHEDULING=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE=1
export P8_CPU_LAYOUT='288-299;300-311;312-323;324-335;96-107;108-119;120-131;132-143'
export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
export SGLANG_LOG_FORWARD_ITERS=1
unset PROFILE MAX_TOTAL_TOKENS NUMA_NODES
export HCCL_BUFFSIZE=200 DEEPEP_HCCL_BUFFSIZE=120
unset SGLANG_NPU_DEEPGEMM_PD_OVERLAP SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM
export SGLANG_NPU_USE_MULTI_STREAM=1 SGLANG_MHC_IMPL=torch_native SGLANG_NPU_DSV41_MQSMLA=1
export SGLANG_NPU_PREFILL_MHC_REUSE_FP32=1 SGLANG_NPU_PREFILL_ENGRAM_EXACT_WORKSPACE=1
export SGLANG_NPU_EXPERIMENT_DEEPGEMM_PREFILL_TILING=0 SGLANG_NPU_EXPERIMENT_DEFER_PREFILL_FENCE=0
export SGLANG_NPU_EXPERIMENT_PREFILL_NATIVE_WQKV_REUSE=1
export SGLANG_NPU_DECODER_TAIL_GRAPH_MAX_PREFILL_CHUNK_ROWS=32768
export SGLANG_NPU_DECODER_TAIL_GRAPH_CAPTURE_QUEUE_SWITCH=1 SGLANG_NPU_DECODER_TAIL_GRAPH_ON_DEMAND=1
export SGLANG_NPU_DECODER_TAIL_GRAPH_PRESERVE_MHC_STATE=1 SGLANG_NPU_TAIL_GRAPH_EXACT_MULTI_REQUEST=1
export SGLANG_NPU_TAIL_GRAPH_EXACT_MIN_ROWS=128 SGLANG_NPU_TAIL_GRAPH_EXACT_MAX_ROWS=512
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_NPU=1 SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=1
export SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=1024
mkdir -p "$WORK_DIR" "$DG_JIT_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR"
cd "$SGLANG_PATH/scripts/sglang_cann93_benchmark"
echo "DeepSeek-V4.1-Flash-1214 | fd5cd0a | chunk=4096 | EP8 DP8 CP1 | requests/DP=64 | warmup=20 measure=40"
extra=()
case "$act" in
    run) ;;
    check) extra=(--check) ;;
    *) exit 2 ;;
esac
exec 3>"$out/command"
BASH_XTRACEFD=3
set -x
bash run_sweep.sh single --mode prefill --model-path "$MODEL_PATH" \
    --ep 8 --attn-dp-size 8 --cp 1 --affinity local12 \
    --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096 \
    --chunksize 4096 --prefill-num-requests 64 --max-total-tokens 196608 \
    --warmup_steps 20 --measure_steps 40 \
    --enable-deepmegamoe --no-engram-offload --force_load_balance \
    --num_redundant_experts 0 --no-enable-eplb \
    --mem-fraction-static 0.85 --yoco_clip 140 --watchdog-timeout 1200 \
    --run-dir "$out/raw" --result_jsonl "$out/result.jsonl" --tracing_path "$out/traces" \
    --max-running-requests 128 "${extra[@]}"
set +x
