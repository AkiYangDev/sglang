#!/bin/bash
# Run from the checked-out evidence directory after the main study's prepare.sh.
set -euo pipefail
case "$1" in
    fp32|bf16|mix) gate=1 ;;
    native) gate=0 ;;
    *) echo "Expected fp32, bf16, mix or native"; exit 2 ;;
esac
case "$2" in
    server|client) ;;
    *) echo "Expected server or client"; exit 2 ;;
esac
: "${MODEL_PATH:?Set MODEL_PATH to the checkpoint}"
export SGLANG_ADMIN_API_KEY=$(cat .admin-key)
here=$PWD
run="runs/router-$1"
export ROUTE_OUT="$PWD/$run"
export PYTHONPATH="$ROUTE_OUT/stack/python:$ROUTE_OUT/pkg:$here:${PYTHONPATH:-}"
if [[ $2 == server ]]; then
    mkdir -p runs
    mkdir "$run"
    cp -a stack pkg "$run/"
    case "$1" in
        fp32|bf16) python3 inject2.py "$run/stack/python" ;;
        mix) python3 isolate_gate17.py "$run/stack/python" ;;
    esac
    if [[ $1 == bf16 || $1 == mix ]]; then python3 patch_gate.py "$run/pkg"; fi
    sed -e "s/tree=stack; gate=1/tree=stack; gate=$gate/" -e 's/55681/24610/' launch.sh > "$run/launch.sh"
    export CANNBOTDSL_CACHE_DIR="$PWD/dsl93"
    cd "$run"
    export HOME="$PWD/home"
    mkdir -p "$HOME"
    unset XDG_CACHE_HOME
    bash launch.sh stack2 > server.log 2>&1
else
    client=route_run.py
    if [[ $1 == mix ]]; then client=isolate_client.py; else test -f diamond-private.jsonl; fi
    export TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
    export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH"|tr ':' '\n'|grep -v /devlib/device|paste -sd:)
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    cd "$run"
    export HOME="$PWD/home" TORCH_EXTENSIONS_DIR="$PWD/ext93"
    unset XDG_CACHE_HOME
    python3 -u "$here/$client" "$PWD" 2>&1 | tee client.log
fi
