set -eo pipefail
export PYTHONPATH="$PWD/benchmark:${PYTHONPATH:-}"
stamp=$(ls -1d outputs/default/20*/ |sort |tail -1|cut -d/ -f3)
test -s "outputs/default/$stamp/performances/vllm-api-stream-chat/gsm8k.json"
mkdir stable
cp -a "outputs/default/$stamp" stable/
export stamp
script -qefc 'ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf --mode perf_viz --summarizer stable_stage --work-dir ./stable --reuse "$stamp" --debug' stable/terminal.tty 2>&1|tee stable/terminal.log
