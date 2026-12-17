#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export MODEL_PATH="${MODEL_PATH:-/weights}" PYTHONPATH="$PWD/${CLIENT_DIR:-client}/python:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 no_proxy=127.0.0.1,localhost
unset SGLANG_IS_IN_CI http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
tag=${1:-trial}
if (( $# )); then shift; fi
if (( $# == 0 )); then set -- warm round1 round2; fi
url=http://127.0.0.1:30000
mkdir -p "$tag-test"
curl -fsS "$url/server_info" >"$tag-test/server.json"
for run in "$@"; do
  out="$tag-test/$run"
  mkdir "$out"
  n=2048
  warmups=0
  if [[ "$run" == warm ]]; then n=448; warmups=16; fi
  echo "$tag $run $(date -Iseconds)" | tee -a progress
  curl -fsS "$url/metrics" > "$out/before"
  python3 -m sglang.benchmark.steady_state_serving \
    --steady-state-concurrency-ratio 0.8 --steady-state-output-file "$out/steady.jsonl" \
    --backend sglang --host 127.0.0.1 --port 30000 \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" --served-model-name dsv4 \
    --dataset-name generated-shared-prefix --gsp-num-groups 1 \
    --gsp-prompts-per-group "$n" --gsp-system-prompt-len 131072 \
    --gsp-question-len 0 --gsp-output-len 1024 --gsp-range-ratio 1.0 \
    --num-prompts "$n" --max-concurrency 512 --request-rate inf \
    --warmup-requests "$warmups" --seed 100 --temperature 0 \
    --tokenize-prompt --cache-report --output-details \
    --output-file "$out/result.jsonl" 2>&1 | tee "$out/terminal.log"
  curl -fsS "$url/metrics" > "$out/after"
  python3 audit.py "$out" "$n"
  if [[ $run != warm ]]; then python3 steady.py "$out"; fi
done
