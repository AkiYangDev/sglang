#!/usr/bin/env bash
set -eo pipefail
source client.sh
# Run dataset.py in a fresh directory before starting this comparison.
# Use the original files under new names. Keep the reference files unchanged.
ln w6.jsonl w7.jsonl
ln link6.jsonl link7.jsonl
ln h140.jsonl a7140.jsonl
ln r140.jsonl b7140.jsonl

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip "$P_HOST" --host-port 32151 --path /weights \
  --custom-dataset-path "$PWD/pwarm.jsonl" --summarizer default_perf \
  --num-prompts 8 --batch-size 8 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir p7warm

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/w7.jsonl" --summarizer default_perf \
  --num-prompts 8 --batch-size 8 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir w7
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/link7.jsonl" --summarizer default_perf \
  --num-prompts 64 --batch-size 64 --request-rate 0 \
  --max-out-len 1 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir link7
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/a7140.jsonl" --summarizer default_perf \
  --num-prompts 560 --batch-size 140 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir a7140
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 32153 --path /weights \
  --custom-dataset-path "$PWD/b7140.jsonl" --summarizer default_perf \
  --num-prompts 560 --batch-size 140 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir b7140
