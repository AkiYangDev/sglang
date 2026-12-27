#!/usr/bin/env bash
set -eu
: "${VISION_MODEL:?Set VISION_MODEL to the checkpoint directory}"
tag=${1:?Pass a mode}
world=${2:-4}
case "$world" in 2|4|8) ;; *) echo "Use 2, 4 or 8 devices" >&2; exit 1 ;; esac
export SGLANG_NPU_VIT_FUSION=0 SGLANG_NPU_VIT_GRAPH_CAPACITY=0
export TRIAL=${3:-abba}
case "$TRIAL" in abba|fresh) ;; *) exit 1 ;; esac
case "$tag" in
    replay) export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=6 ;;
    native) test "$TRIAL" = fresh ;;
    *) echo "Use native or replay" >&2;exit 1 ;;
esac
export TAG=$tag WORLD=$world HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 HCCL_DETERMINISTIC=strict HCCL_OP_EXPANSION_MODE=AIV
here=$(cd "$(dirname "$0")" && pwd)
dest=$(mktemp -d "./tp-${tag}-${world}-XXXXXX")
echo "Logs in $dest"
export STORE="$(realpath "$dest")/rendezvous"
file=compare.py
pids=()
for rank in $(seq 0 $((world-1))); do
    timeout -k 5s 360s python3 -Bu "$here/$file" "$rank" >"$dest/$rank.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
if [ "$status" -ne 0 ];then tail -n 10 "$dest"/*.log; exit "$status";fi
for rank in $(seq 0 $((world-1))); do
    grep -Fx "PASS $tag $world $rank" "$dest/$rank.log"
done
