## Ascend 910C × 8 · 128K 纯 Prefill · 2026-12-17

**推荐 MegaMoE + 动态 EPLB，单卡输入 3575.39 tok/s，平均 TTFT 8.67 秒。** 满足平均 TTFT 低于 20 秒的要求，尚未达到单卡输入超过 10000 tok/s 的目标。

DeepSeek-V4.1-Flash-1017 W4A8，CANN 9.2 B069.post2，[release/20261215 的 f009ce98](https://github.com/Ascend/sglang/commit/f009ce98cb55440a35375756a4e05fc311159e90)。仅修改启动配置。TP16、CP16、DP1、EP16，关闭前缀缓存和投机解码。每条输入 131072、输出 1，实际预填充两段各 65536，缓存命中 0。单 token 输出没有 TPOT。

| 预填充时的 MoE 方案 | Mean TTFT (ms) | Mean E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) | 相对 AllToAllV |
|---|---:|---:|---:|---:|---:|
| MegaMoE + 动态 EPLB | 8668.7 | 8669.0 | 28603.13 | **3575.39** | +11.76% |
| MegaMoE | 8704.3 | 8704.7 | 28265.01 | **3533.13** | +10.44% |
| AllToAllV | 9606.8 | 9607.3 | 25593.09 | **3199.14** | +0.00% |

各组均为原生 AISBench 3.1.0，客户端并发 2、8 条请求、不限速，使用相同的 8 条 GSM8K 长输入，另预热 1 条。各组均为 8 成功、0 失败，按输入内容逐条核对首 token，与 AllToAllV 一致。首 token 核对只覆盖本轮样本。吞吐按完整测试时间计算，整机输入吞吐除以 8 张物理卡。并发上限 16、64 条请求的不限速和限速结果保留在下方。

[完整启动脚本](start.sh) · [数据准备](prep_p.py)

#### MegaMoE + 动态 EPLB

[原始终端输出](mbl/terminal.log) · [AISBench CSV](mbl/mbl.stats.csv) · [逐请求时间戳](mbl/mbl.rows.csv) · [实际分块和缓存](mbl/prefill.csv)

![MegaMoE + 动态 EPLB 终端截图](mbl/terminal.png)

### 复测推荐配置

两个终端进入同一个解压目录，将 `/weights` 改为实际权重目录。环境使用 CANN 9.2 B069.post2、ATB、torch 与 torch_npu 2.13、sgl_kernel_npu 2026.11.0.post4 和 AISBench 3.1.0。

终端一启动服务。已有对应代码的机器可直接设置 `SGLANG_PATH`。

```bash
set -eo pipefail
git init -q sglang
git -C sglang fetch --depth=1 https://github.com/Ascend/sglang.git f009ce98cb55440a35375756a4e05fc311159e90
git -C sglang checkout --detach FETCH_HEAD
export SGLANG_PATH="$PWD/sglang" MODEL_PATH=/weights
bash start.sh 2>&1 | tee service.log
```

终端二等到 `The server is fired up` 后再执行。准备脚本将不同的 [GSM8K](https://github.com/openai/grade-school-math) 问题分别重复、截断为 131068 token，加上聊天模板的 4 个 token。低并发对照取前 8 条。发压和统计由 AISBench 完成。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
python3 prepare_c2.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir mbl
```

<details>
<summary>展开完整启动参数</summary>

```bash
#!/bin/bash
set -eo pipefail
export MODEL_PATH="${MODEL_PATH:-/weights}"
: "${SGLANG_PATH:?Set SGLANG_PATH to the SGLang checkout}"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$SGLANG_PATH/python:$PYTHONPATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE

export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=0
export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1400
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=1
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DSV4_GRAPH_MAX_SEQ=139264
export HCCL_IF_BASE_PORT=61800

export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGLANG_NPU_DSV41_PAGED_INDEXER=1
export SGLANG_OPT_DSV41_A3_PAGED_EXTEND_INDEXER=1
export SGLANG_NPU_DSV41_PAGED_INDEXER_MIN_SEQ=24576
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_A3_FUSED_ENGRAM_GATE=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_NPU_USE_FIAS_V2_BSND=1
export XDG_CACHE_HOME=$PWD/cache
export SGL_MEGA_MOE_ARCH22_IMPL=ascendc
export SGLANG_NPU_MEGA_MOE_FAST_PREP=1
export SGLANG_NPU_MEGA_MOE_FUSE_SHARED_EXPERT=1
exec python3 -u -m sglang.launch_server \
 --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30128 \
 --tp-size 16 --ep-size 16 --attn-dp-size 1 --attn-cp-size 16 --enable-prefill-cp --cp-strategy interleave --enable-dp-lm-head \
 --page-size 128 --trust-remote-code --device npu --attention-backend dsv4 \
 --watchdog-timeout 1200 --max-running-requests 16 --mem-fraction-static 0.86 \
 --max-total-tokens 163840 --max-prefill-tokens 131072 --chunked-prefill-size 65536 --context-length 139264 \
 --disable-radix-cache --swa-full-tokens-ratio 0.84 --swa-prefix-tails 64 --disable-overlap-schedule --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
 --reasoning-parser deepseek-v4 --language-model-only \
 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"fused_op","fused_op_max_tokens_per_rank":4096,"decode":"low_latency"}' \
 --engram-config '{"placement":"cpu","replication":"per_node"}' --disable-shared-experts-fusion \
 --enable-metrics --enable-cache-report --disable-decode-cuda-graph --disable-prefill-cuda-graph --enable-eplb --ep-num-redundant-experts 64 --ep-dispatch-algorithm dynamic --eplb-rebalance-num-iterations 8 --expert-distribution-recorder-buffer-size 8
```

</details>

### 哪些环节最耗时

单独采集预热后同一条 128K 请求。以下按每个逻辑设备的算子起止时间去除重叠，再取 16 个设备的中位数。采集期间的耗时仅用于定位，不计入上表成绩。

- [AllToAllV 时间线汇总](hp.json) 中，从第一项设备任务到最后一项结束约 5118 ms，其中 AllToAllV 约 1355 ms，含等待。两类索引算子分别约 906 和 422 ms。按 [专家输入行数](spread.json) 看，80 次专家计算里，每次最忙设备与平均设备的行数比值中位数为 2.54。
- [MegaMoE 时间线汇总](mp.json) 中，设备跨度约 4765 ms。可见 80 次 SglMegaMoe，合计约 1834 ms，包含专家计算和通信，不能直接与单独的 AllToAllV 时间相减。两个索引算子的耗时基本不变。每个逻辑设备每段处理 4096 个位置，正好对应这组 MegaMoE 配置的容量。
- 动态 EPLB 组在 MegaMoE 上增加 64 个冗余专家，使用 `--ep-dispatch-algorithm dynamic`，每 8 次前向尝试调整分布，全程未指定静态专家布局。正式窗口里主进程日志记录了两次均衡，分别报告 2.378 秒和 1.081 秒。这些开销已计入全程。该组比只开 MegaMoE 高 1.20%，每组仅 8 条，尚不能据此判定为稳定收益。复测只开 MegaMoE 的配置可使用 `start-m64.sh`，AllToAllV 对照使用 `start-h64.sh`。

<details>
<summary>其他对照组的原始终端截图</summary>

#### AllToAllV

[原始终端输出](h64/terminal.log) · [AISBench CSV](h64/h64.stats.csv) · [逐请求时间戳](h64/h64.rows.csv) · [实际分块和缓存](h64/prefill.csv)

![AllToAllV 终端截图](h64/terminal.png)

#### MegaMoE

[原始终端输出](m64/terminal.log) · [AISBench CSV](m64/m64.stats.csv) · [逐请求时间戳](m64/m64.rows.csv) · [实际分块和缓存](m64/prefill.csv)

![MegaMoE 终端截图](m64/terminal.png)


</details>
