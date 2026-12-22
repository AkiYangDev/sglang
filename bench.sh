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
  --work-dir p6warm

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/w6.jsonl" --summarizer default_perf \
  --num-prompts 8 --batch-size 8 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir w6

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/link6.jsonl" --summarizer default_perf \
  --num-prompts 64 --batch-size 64 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir link6

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/d6c120.jsonl" --summarizer default_perf \
  --num-prompts 480 --batch-size 120 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir d6c120

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/c100.jsonl" --summarizer default_perf \
  --num-prompts 400 --batch-size 100 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir c100

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/h120.jsonl" --summarizer default_perf \
  --num-prompts 480 --batch-size 120 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir h120

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/h160.jsonl" --summarizer default_perf \
  --num-prompts 640 --batch-size 160 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir h160

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/h140.jsonl" --summarizer default_perf \
  --num-prompts 560 --batch-size 140 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir h140

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/r140.jsonl" --summarizer default_perf \
  --num-prompts 560 --batch-size 140 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir r140
