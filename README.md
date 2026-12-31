# GPQA Diamond on the five-PR NPU build

[PR #63114](https://github.com/sgl-project/sglang/pull/63114) at 84d96591 with MegaGate and DeepGEMM MegaMoE enabled. **183/198 (92.42%)** with 198 HTTP 200 responses, 198 normal stops, 0 token-limit stops and 0 unparsed answers. The denominator includes all questions. One sample per question, temperature 1, no request seed. This is a text-only integration check. It cannot isolate the effect of any PR or validate visual routing.

![Live sgl-eval terminal at completion](full5.png)

[Terminal stream](eval.log) · [Evaluator metrics](full5-metrics.json) · [Completeness audit](audit.log) · [Server settings and HTTP counts](full5-server.json)

The screenshot captures an xterm.js terminal receiving the evaluation PTY stream. Its input matched the saved evaluator log byte for byte. The server captured decode graphs on all eight ranks. Of the sampled Decode log lines, 9,162 reported graph execution and 22 did not. These counts are log entries across ranks, not requests. [MegaGate JIT](mega_gate.txt) shows CANN compatibility enabled. [MegaMoE JIT](mega_moe.txt) includes one shared expert and a post-scale of 1.5 (FP32 bits 1069547520). These excerpts come from a fresh kernel cache.

## Runtime

Eight 28-core 950DT NPUs, CANN 9.3.0.P250, PyTorch 2.13.0, torch-npu 2.13.0.post1, DeepSeek V4.1 Flash-1214, DeepGEMM-Ascend b37634a (wheel source 4c483443e7a2). The sgl-kernel-npu package used the [#1404 MoE bindings](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) at 8d622a2a and the [#1396 attention change](https://github.com/sgl-project/sgl-kernel-npu/pull/1396) at a224837.

SGLang main 28659dbc with #63114 84d96591, #61681 03976314, #63242 6208306c, #63366 bf025ef4 and #63445 23f8b416. The runtime patch includes the local conflict resolutions in mega_gate.py, ascend_ops.py and deepseek_v2.py. From a clean SGLang checkout with the evidence directory in EVIDENCE, run

~~~bash
git switch --detach 28659dbc779bae5f17eeec9808c3023c6e586968
git apply --index "$EVIDENCE/runtime.patch"
test "$(git rev-parse "$(git write-tree):python/sglang")" = 98f21bdffa7a992e2e424b674728aac340b66992
export PYTHONPATH="$PWD/python:$PYTHONPATH"
~~~

Set MODEL_PATH to the local checkpoint. Confirm the correct UBMEM network layer for the host. This run used layer 0. The generic shared-expert fusion switch leaves the provider's shared FFN enabled.

~~~bash
export DG_EP8_NETWORK_LAYER_INDEX=0 DG_MEGA_GATE_CANN_COMPAT=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_NPU_ENGRAM_PREFILL_REDUCE_ROWS=512
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 SGLANG_WARMUP_TIMEOUT=1500
export TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2
cfg='{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only --reasoning-parser deepseek-v4 \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$cfg" \
  --disable-shared-experts-fusion --context-length 131072 \
  --chunked-prefill-size 8192 --max-running-requests 128 \
  --mem-fraction-static 0.875 --max-total-tokens 393216 --random-seed 61681 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 16 --cuda-graph-bs-decode 1 2 4 8 12 16 \
  --host 127.0.0.1 --port 30178 --dist-init-addr 127.0.0.1:55781
~~~

Once the server is ready, use a separate sgl-eval 0.1.3 environment and the 198-question Diamond input (SHA256 b0f7cc83215b28f9070723824ca25da4f96ec2dee43fdfa30c380b06b4343d19).

~~~bash
sgl-eval run gpqa --base-url http://127.0.0.1:30178/v1 --model dsv41 \
  --num-examples 198 --n-repeats 1 --num-threads 128 \
  --temperature 1 --top-p 1 --thinking --reasoning-effort max --max-tokens 125000 \
  --from-dataset diamond.jsonl --out-dir results
python "$EVIDENCE/audit.py" results/sgl_eval_gpqa_*
~~~

[Per-question outcomes](paired.csv) use the original input order. The previous column is the earlier all-on run at python/sglang tree dadc3af5 (186/198), with the same checkpoint metadata, input and sampling settings. 3 changed from incorrect to correct and 6 changed from correct to incorrect. Sampling varies between runs. No separate CANN baseline was run on this revision. The dataset, responses and reasoning traces are excluded. The SGLang runtime is identified by the Git tree above. The ns_commit_sha field belongs to the evaluator.
