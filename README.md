# MegaGate validation at f79378d8

[PR #61681](https://github.com/sgl-project/sglang/pull/61681) · five-PR integration · language only

**185/198 (93.43%)** on DeepSeek V4.1 Flash-1214, with MegaGate and DeepGEMM MegaMoE enabled. All 198 questions returned HTTP 200. The evaluator recorded 198 normal stops, 0 token-limit stops and 198 parsed choices. The request window was 884.40 seconds.

![Live sgl-eval terminal](full81.png)

[Terminal PTY](eval.log) · [Metrics](full81-metrics.json) · [Completeness](audit.log) · [Server settings](full81-server.json)

The live terminal received the original PTY stream. Its bytes matched the saved evaluator log. The dataset, generations and reasoning traces are excluded.

The server captured decode graphs on all eight ranks. Both [Gate compatibility](mega_gate.txt) and [one shared expert with post-scale 1.5](mega_moe.txt) were checked in the fresh JIT cache. The launch command requests a global chunk size of 8,192. With attention DP8, the effective value in the worker log is 1,024.

The [previous five-PR run](https://github.com/AkiYangDev/sglang/tree/43dd0db0a4a929ae948ce6378960f70c1e50fb83) scored 183/198 on the same questions with matching generation and serving settings. [Paired results](paired.csv) show 5 changes from incorrect to correct and 3 from correct to incorrect. Both the base and the MegaGate revision changed. Each run sampled once per question at temperature 1 without request seeds. This comparison cannot establish a causal accuracy change or measure the effect of the router in isolation.

## Source and tests

Use [runtime.patch](runtime.patch) on main for the complete measured runtime. To apply only the MegaGate changes to main 205a2b87 with #63114 at 84d96591 already merged, use [after-63114.patch](after-63114.patch) instead. [All 60 orders with #63114 first relative to MegaGate](orders.log) produced the same tree using that follow-up patch. In that version the provider owns its dispatcher field, and the launch site checks whether Combine already includes the shared FFN.

[CPU excerpts](cpufinal.log) and [950DT excerpts](npufinal.log) show the combined tree first, then the standalone PR. The Ascend suite adds the device-only routing tests. The second CPU suite covers shared experts, DeepGEMM API, DSV4 routing and rank synchronization. The masked-row probe used the real gate and a stand-in recorder and provider. [EP counts](ep_cpu.log), [staged routing](staged.log) and [GPU/SAIL selection](shared.log) are CPU simulations. The EP counts describe destinations before the operator runs.

## Runtime

Eight 28-core 950DT NPUs, CANN 9.3.0.P250, PyTorch 2.13.0, torch-npu 2.13.0.post1, DeepSeek V4.1 Flash-1214, DeepGEMM-Ascend b37634a (wheel source 4c483443e7a2). The sgl-kernel-npu package used the [#1404 MoE bindings](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) at 8d622a2a and the [#1396 attention change](https://github.com/sgl-project/sgl-kernel-npu/pull/1396) at a224837.

SGLang main 205a2b87 with #63114 84d96591, #61681 f79378d8, #63242 6208306c, #63366 bf025ef4 and #63445 23f8b416. The runtime patch includes the resolution in deepseek_v2.py that preserves the shared FFN guard. From a clean SGLang checkout with the evidence directory in EVIDENCE, run

~~~bash
git switch --detach 205a2b87295e8b4ad5de8e5d9a284c895e59130d
git apply --index "$EVIDENCE/runtime.patch"
test "$(git rev-parse "$(git write-tree):python/sglang")" = 080553899891c43e9322ea7317e29ca0c501c6dc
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
