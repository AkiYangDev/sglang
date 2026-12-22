#!/usr/bin/env bash
set -eo pipefail
source client.sh
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip "$P_HOST" --host-port 32151 --path /weights \
  --custom-dataset-path "$PWD/pwarm.jsonl" --summarizer default_perf \
  --num-prompts 8 --batch-size 8 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir pwarm
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/warm.jsonl" --summarizer default_perf \
  --num-prompts 8 --batch-size 8 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir warm
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/smoke.jsonl" --summarizer default_perf \
  --num-prompts 8 --batch-size 8 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir smoke
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/c160.jsonl" --summarizer default_perf \
  --num-prompts 640 --batch-size 160 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir c160
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/c120.jsonl" --summarizer default_perf \
  --num-prompts 480 --batch-size 120 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir c120
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/c160hot.jsonl" --summarizer default_perf \
  --num-prompts 640 --batch-size 160 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir c160hot
