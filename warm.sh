ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "$MODEL_PATH" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer default_perf \
  --num-prompts 448 --batch-size 448 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./warm
