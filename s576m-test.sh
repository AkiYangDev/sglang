ais_bench --mode perf --models vllm_api_general_stream --model-name dsv4 \
  --host-port 30000 --path /weights --custom-dataset-path ./prefix.jsonl \
  --num-warmups 448 --num-prompts 2304 --batch-size 576 --request-rate 0 \
  --max-out-len 1024 --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --summarizer stable_stage --work-dir ./ais-stable
