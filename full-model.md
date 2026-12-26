## Full-model comparison

Use one Ascend 950 node with eight 32-core devices, CANN 9.3.0.P250, torch 2.13.0, torch-npu 2.13.0.post1, sgl-kernel-npu 2026.11.0.post4 and the [full DeepGEMM-Ascend e6f54c1 wheel](https://github.com/AkiYangDev/DeepGEMM-Ascend/releases/tag/ep8-e6f54c1-torch2.13). Use the same DeepSeek V4.1 Flash checkpoint (1214, MXFP4 experts) for both runs. Set `MODEL_PATH` to its local directory. Use a fresh server for each run. Run the client on the server host in a separate shell with the same admin key. The key is needed only for profiling.

| Run | SGLang commit | Gate | MoE |
| --- | --- | --- | --- |
| cann | `eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3` | Standard | CANN |
| both | `435cd1a96f1228e8a76ec7303979f5ea79510170` | DeepGEMM MegaGate | DeepGEMM with a shared expert |
| moe | `368067ad31e39db5ccdbb50fc11a00968b7d415b` | Standard | DeepGEMM with a shared expert |

### Server

From the matching SGLang checkout in an environment with its dependencies installed, choose `RUN=cann`, `RUN=moe` or `RUN=both`. The linked `compare.py` is independent of the checkout.

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export SGLANG_NPU_ENGRAM_PREFILL_REDUCE_ROWS=512 SGLANG_WARMUP_TIMEOUT=1500
export CANNBOTDSL_CACHE_DIR="$PWD/dsl"
mkdir -p "$CANNBOTDSL_CACHE_DIR"
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=0
case "$RUN" in
  cann) cfg='{"prefill":"fused_op","decode":"fused_op"}' ;;
  moe|both) cfg='{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' ;;
  *) exit 2 ;;
esac
if [[ "$RUN" == both ]]; then export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1; fi
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$cfg" \
  --disable-shared-experts-fusion --context-length 8192 \
  --chunked-prefill-size 8192 --max-running-requests 16 \
  --mem-fraction-static 0.875 --max-total-tokens 24576 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 2 --cuda-graph-bs-decode 1 2 \
  --host 127.0.0.1 --port 30168 --dist-init-addr 127.0.0.1:55681
```

### Client

Set `RUN` as above. The server must have write access to the client's working directory for trace export.

```bash
python3 compare.py "$RUN"
python3 compare.py "$RUN" profile
```

Each call to `/generate` carries 16 sequences. The timed run uses one warmup batch (32 output tokens) and three measured batches (128 output tokens) with fresh seeded random IDs, 256 input tokens per sequence and greedy decoding with EOS ignored. Output throughput divides 2,048 generated tokens by client wall time for the complete batch. E2E averages the 48 server-reported request latencies. Only the second command enables profiling. Use the 10 decode steps, excluding the preceding prefill trace.

[Download rank 0 traces](ascend950-full-model-368067ad.zip). In MindStudio Insight import each `ASCEND_PROFILER_OUTPUT` directory. Open Operator for counts and Timeline to locate the ten `step[DECODE bs=2]` markers. Each screenshot shows the chart and operator table for that run.

[Before](AB61681cann.png) · [After](AB61681moe.png) · [Before client output](bench-cann.log) · [After client output](bench-moe.log)

### Paired task check

The input is a fixed 1,000-example GSM8K 8-shot JSONL subset. Each line has a `conversations` array with a human prompt (including exemplars and chat delimiters) and a reference GPT answer. The uncompressed SHA-256 is `f3fff0327e912b3a63ce8bcbd4a4a6c39b4dee30851171d7a8ce288c6f2ffb2a`. The dataset and generated texts are excluded from the attachments. Use a clean output directory for a new run. The client resumes by row index if interrupted.

Run the following commands from the client directory, restarting the server with the matching checkout between runs.

```bash
gzip -c gsm8k_8shot_formal.jsonl > gsm8k.jsonl.gz
# RUN=cann on the parent
python3 gsm8k.py base93
# RUN=both on the PR
python3 gsm8k.py both93
python3 paired.py both93
```

The client uses 16 concurrent greedy requests with a 512-token cap. It compares the last number in each response to the reference after removing commas. A response without a number counts as incorrect. The paired interval uses the sample standard error of the per-question differences. The 48-sequence throughput check uses separate inputs and does not contribute to the task score.
