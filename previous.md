## 128K 纯 Prefill｜并发 12，48 条，前缀命中 0%

**原生 AISBench 主测单卡输入 11074.81 tok/s，平均 TTFT 17.74 秒，最大 17.94 秒。** 同一台 Ascend 910C 八卡机沿用这 48 条输入，按 [#43 的命令写法](https://github.com/vstone-w/sglang/issues/43#issuecomment-7796005260) 复测两次，单卡输入分别为 **10954.13、11046.62 tok/s**，平均 TTFT 分别为 **17.93、17.78 秒**。比较启动配置时请保留 `--dataset`，这样每次发给服务的内容相同。

```bash
python3 ./aisbench_test.py --dataset "$PWD/c12-128k.jsonl" --input_len 131068 --output_len 1 --data_num 48 --concurrency 12 --request_rate 0 --dataset_type normal --dp 16 --npu_num 16
```

| 测试 | 成功/总数 | QPS | 平均 TTFT (ms) | P90 TTFT (ms) | 最大 TTFT (ms) | 平均 E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 AISBench 主测 | 48/48 | 0.6760 | 17736.2 | 17914.6 | 17937.9 | 17736.7 | 88598.47 | **11074.81** |
| [固定输入复测 1](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/terminal.png) | 48/48 | 0.6686 | 17930.5 | 18210.6 | 18231.8 | 17931.1 | 87633.02 | **10954.13** |
| [固定输入复测 2](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/terminal.png) | 48/48 | 0.6742 | 17780.4 | 17928.0 | 17970.1 | 17780.8 | 88372.93 | **11046.62** |
| 原生 AISBench 另一组 48 条 | 48/48 | 0.6766 | 17718.7 | 17801.1 | 17849.9 | 17718.9 | 88685.81 | **11085.73** |

- 每轮 48 条全部成功，每条实际输入 131072、输出 1。每轮 6291456 个输入 token，384 个分块均命中 0 个缓存 token。只输出首 token，**平均 TPOT 不适用**。
- 表中统计从首条请求发出到末条结束的全程，`--request_rate 0` 表示不限速。物理卡输入吞吐取 **Input Token Throughput ÷ 8**。`--dp 16 --npu_num 16` 对应 16 个逻辑设备。
- 主测与两轮固定输入复测的 48 个输入哈希、首 token 均逐条一致。最后一行换成另 48 道题。以上均为动态专家均衡完成后的热服务结果，目标为平均 TTFT < 20 秒且单卡输入 > 10000 tok/s。

**固定输入复测 1 · AISBench 原始终端**　[终端原文](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/terminal.log) · [AISBench CSV](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/match12.stats.csv) · [请求时间戳](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/match12.rows.csv) · [服务端分块与缓存](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/match12.chunks.csv) · [输入与输出哈希](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/match12.sha.json)

![固定输入复测 1 · AISBench 原始终端](https://raw.githubusercontent.com/AkiYangDev/sglang/98b710768cbdd76dc3abe34d797aaaa30138bf86/match12/terminal.png)

### 终端一，启动服务

单机 8 张 Ascend 910C，CANN 9.2 B069.post2、ATB、sgl-kernel-npu 2026.11.0.post4。模型为 DeepSeek-V4.1-Flash-1017 W4A8。使用 [Ascend/sglang release/20261215 的 1633629b](https://github.com/Ascend/sglang/tree/1633629bb62eef364074aee22327bdd0563d9b0b)，包含 #1599、#1600，`python/` 下 7182 个文件与该提交一致。TP16、Attention DP16、EP16，MegaMoE 配合动态 EPLB，关闭 CP 和前缀缓存，未用静态专家布局或额外补丁。

把 `/weights` 和 `/sglang` 改成模型目录和源码仓库根目录。整段在同一终端运行，看到 `The server is fired up and ready to roll!` 后保留进程，在同一容器打开第二个终端。

```bash
set -eo pipefail
export MODEL_PATH=/weights
export SGLANG_PATH=/sglang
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

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=4096
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE=128
export SGLANG_NPU_A3_FUSED_ENGRAM_GATE=1
export SGLANG_OPT_SCHEDULER_SHM_SYNC=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_NPU_USE_FIAS_V2_BSND=1
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGLANG_OPT_DSV41_A3_DP_INFLIGHT=1
export SGLANG_OPT_DSV41_A3_DP_FEEDBACK=1
export SGLANG_NPU_DSV41_PAGED_INDEXER=0
export SGL_MEGA_MOE_ARCH22_IMPL=ascendc
export SGLANG_NPU_MEGA_MOE_FAST_PREP=1
export SGLANG_NPU_MEGA_MOE_FUSE_SHARED_EXPERT=1
export SGLANG_OPT_DSV41_A3_EPLB_BOOTSTRAP=1
export SGLANG_OPT_DSV41_A3_EPLB_SHARD=1
export SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY=1
export SGL_IDLE_COALESCE_MS=230
export SGL_IDLE_COALESCE_QUIET_MS=56
export XDG_CACHE_HOME=$PWD/cache
exec python3 -u -m sglang.launch_server \
 --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30128 \
 --tp-size 16 --page-size 128 --trust-remote-code --device npu \
 --attention-backend dsv4 --attn-dp-size 16 --enable-dp-lm-head \
 --watchdog-timeout 1200 --max-running-requests 64 --mem-fraction-static 0.76 \
 --max-total-tokens 163840 --swa-full-tokens-ratio 0.7 \
 --max-prefill-tokens 1048576 --chunked-prefill-size 262144 --context-length 139264 \
 --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
 --reasoning-parser deepseek-v4 --language-model-only \
 --moe-a2a-backend ascend_ops \
 --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_max_tokens_per_rank":4096}' \
 --engram-config '{"placement":"cpu","replication":"per_node"}' \
 --disable-shared-experts-fusion --enable-metrics --enable-cache-report \
 --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache --enable-encoder-swa-bounded-replay --enable-decoder-swa-bounded-replay \
 --load-balance-method total_requests --load-snapshot-publish-interval 1 \
 --enable-eplb --ep-dispatch-algorithm dynamic --ep-num-redundant-experts 64 --eplb-rebalance-num-iterations 512 --expert-distribution-recorder-buffer-size 128 --tokenizer-worker-num 8 --detokenizer-worker-num 4
```

### 终端二，运行 AISBench

已有 [aisbench_test.py](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/768058dd651130e32cda787fba187bf437637846) 和固定输入的同事可以直接运行开头的命令。脚本负责传参，实际压测由 AISBench 3.1.0 的 `ais_bench --mode perf` 执行，使用流式 Chat 接口、`default_perf` 和 `--num-warmups 0`。

**首次使用**，在装有 AISBench 3.1.0 的独立可写测试环境执行以下命令。脚本会更新该环境的 GSM8K 测试文件链接和临时模型配置。将 `/weights` 改成终端一使用的路径。固定输入文件仅包含主测的 48 条 JSONL 记录。

```bash
set -eo pipefail
git clone https://github.com/rayn-zzz/aisbench_auto_tools_prefix.git
cd aisbench_auto_tools_prefix
git checkout 768058dd651130e32cda787fba187bf437637846
export MODEL_PATH=/weights
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export AISBENCH_ROOT=$(python3 -c 'import ais_bench, pathlib; print(pathlib.Path(ais_bench.__file__).resolve().parents[1])')
mkdir -p data
cat > config.py <<'PY'
import os
DATASET_PATH = os.path.abspath("data")
WORK_PATH = os.environ["AISBENCH_ROOT"]
MODEL_NAME = "dsv4"
MODEL_PATH = os.environ["MODEL_PATH"]
HOST_IP = "127.0.0.1"
HOST_PORT = "30128"
URL = ""
API_KEY = ""
DEFAULT_PERFORMANCE_TEST = "default_perf"
OUTPUT_DIR = "./outputs/default"
POD_INFO = []
PY
curl -fsSL https://raw.githubusercontent.com/AkiYangDev/sglang/98b710768cbdd76dc3abe34d797aaaa30138bf86/c12-128k.jsonl.gz | gzip -dc > c12-128k.jsonl
echo 'da1b351e00f13eb80e9d689b8257c1f65c59fd7f4aaf8836f8119bc2a410e782  c12-128k.jsonl' | sha256sum -c -
```

**正式测试**，在同一终端、同一目录运行。刚启动的服务请先看下文的预热记录，首次专家重排可能落在测试窗口内。

```bash
python3 ./aisbench_test.py --dataset "$PWD/c12-128k.jsonl" --input_len 131068 --output_len 1 --data_num 48 --concurrency 12 --request_rate 0 --dataset_type normal --dp 16 --npu_num 16
```

`--dataset` 直接读文件，实际条数和长度由文件决定。主测使用 GSM8K 第 1～48 题，每题加换行后重复并截取到 131068 个正文 token。当前模型聊天模板再加 4 个，故终端中 `InputTokens` 的最小值和最大值均为 **131072**。更换模型或模板后请核对这两列。

**固定输入复测 2 · AISBench 原始终端**　[终端原文](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/terminal.log) · [AISBench CSV](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/match2.stats.csv) · [请求时间戳](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/match2.rows.csv) · [服务端分块与缓存](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/match2.chunks.csv) · [输入与输出哈希](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/match2.sha.json)

![固定输入复测 2 · AISBench 原始终端](https://raw.githubusercontent.com/AkiYangDev/sglang/98b710768cbdd76dc3abe34d797aaaa30138bf86/match2/terminal.png)

### 原生 AISBench 主测与独立复测

主测在终端二使用以下命令，工作目录名可自行修改。已用上方命令完成复测的同事可以跳过这一节。

```bash
ais_bench c12.py --mode perf --batch-size 12 --request-rate 0 --num-warmups 0 --debug --work-dir c12dp
```

<details>
<summary>展开原生 AISBench 的 c12.py 完整配置，沿用上面的 48 条输入</summary>

在已设置 `MODEL_PATH` 且有 `c12-128k.jsonl` 的目录中执行一次，再运行本节的 `ais_bench` 命令。以下配置把原机的两个绝对路径改为本机路径。

```bash
mkdir -p short43
ln -s "$PWD/c12-128k.jsonl" short43/test.jsonl
touch short43/train.jsonl
cat > c12.py <<'PY'
import os
datasets=[
    dict(abbr='gsm8k',
        eval_cfg=dict(
            dataset_postprocessor=dict(
                type='ais_bench.benchmark.datasets.gsm8k.gsm8k_dataset_postprocess'),
            evaluator=dict(
                type='ais_bench.benchmark.datasets.gsm8k.Gsm8kEvaluator'),
            pred_postprocessor=dict(
                type='ais_bench.benchmark.datasets.gsm8k.gsm8k_postprocess'),
            pred_role='BOT'),
        infer_cfg=dict(
            inferencer=dict(
                type='ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer'),
            prompt_template=dict(
                template='{question}',
                type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
            retriever=dict(
                prompt_template=dict(
                    template='{question}',
                    type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
                type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
        path=os.path.abspath("short43"),
        reader_cfg=dict(
            input_columns=[
                'question',
                ],
            output_column='answer'),
        type='ais_bench.benchmark.datasets.gsm8k.GSM8KDataset'),
    ]
models=[
    dict(abbr='vllm-api-stream-chat',
        api_key='',
        attr='service',
        batch_size=12,
        generation_kwargs=dict(
            ignore_eos=True,
            temperature=0),
        host_ip='127.0.0.1',
        host_port=30128,
        max_out_len=1,
        model='dsv4',
        path=os.environ["MODEL_PATH"],
        request_rate=0,
        retry=1,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChatStream',
        url=''),
    ]
summarizer=dict(
    calculator=dict(
        stats_list=[
            'Average',
            'Min',
            'Max',
            'Median',
            'P75',
            'P90',
            'P99',
            ],
        type='ais_bench.benchmark.calculators.default_perf_metric_calculator.DefaultPerfMetricCalculator'),
    type='ais_bench.benchmark.summarizers.default_perf.DefaultPerfSummarizer')
PY
```

</details>

最后一组独立复测使用 GSM8K 第 385～432 题，与主测无输入重叠。

#### 主测 · 11074.81 tok/s/卡

[原始终端输出](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/c12dp/terminal.log) · [AISBench CSV](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/c12dp/c12dp.stats.csv) · [逐请求时间戳](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/c12dp/c12dp.rows.csv) · [服务端分块和缓存记录](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/c12dp/c12dp.chunks.csv)

![c12dp 原生 AISBench 终端截图](https://raw.githubusercontent.com/AkiYangDev/sglang/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/c12dp/terminal.png)

#### 独立复测 · 11085.73 tok/s/卡

[原始终端输出](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/confirm12/terminal.log) · [AISBench CSV](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/confirm12/confirm12.stats.csv) · [逐请求时间戳](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/confirm12/confirm12.rows.csv) · [服务端分块和缓存记录](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/confirm12/confirm12.chunks.csv)

![confirm12 原生 AISBench 终端截图](https://raw.githubusercontent.com/AkiYangDev/sglang/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/confirm12/terminal.png)

### 为什么重新抽题后吞吐会下降

去掉 `--dataset` 时，工具的 `normal` 模式会自动抽取 GSM8K 题面并扩展到指定长度，已有同名数据时会复用。下面两轮使用同一份随机输入。服务、请求数、实际长度、并发、限速和缓存设置均不变。

```bash
python3 ./aisbench_test.py --input_len 131068 --output_len 1 --data_num 48 --concurrency 12 --request_rate 0 --dataset_type normal --dp 16 --npu_num 16
```

| 测试 | 成功/总数 | QPS | 平均 TTFT (ms) | P90 TTFT (ms) | 最大 TTFT (ms) | 平均 E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [随机输入首次](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/peer12/terminal.png) | 48/48 | 0.3880 | 28894.5 | 47847.7 | 57060.9 | 28894.8 | 50858.64 | **6357.33** |
| [同一随机输入复测](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/peer2/terminal.png) | 48/48 | 0.4152 | 27854.0 | 45657.9 | 53703.0 | 27854.2 | 54419.81 | **6802.48** |

按发送顺序每 12 条看一组。随机输入的前两组都在约 18 秒内返回首 token，第三组最早与最晚返回首 token 的时间相差 26.06 秒和 23.37 秒。固定输入复测 1 的第三组只相差约 0.04 秒。换回原输入后吞吐恢复，说明对比配置时需要固定输入。仅凭请求时间戳还不能确定具体算子或专家路由的影响。

[随机输入首次逐请求记录](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/peer12/peer12.rows.csv) · [同一随机输入复测记录](https://github.com/AkiYangDev/sglang/blob/98b710768cbdd76dc3abe34d797aaaa30138bf86/peer2/peer2.rows.csv)

### 预热与并发 16 对照

服务启动后先用 192 条 64K 请求预热，均不计入 128K 成绩。首次动态专家重排发生在第一轮 128K 并发 16 测试中，耗时约 2.52 秒。首轮平均 TTFT 21.07 秒，随后按 0.7585 QPS 向下取一位小数至 0.7 限速也未达标。等日志中出现 `A3 online EPLB planned` 和 `rebalance end` 后再测热服务。这里的热服务指算子和专家布局已就绪，前缀缓存一直关闭。

<details>
<summary>查看并发 16 的原始结果和首 token 对照</summary>

| 输入集 | 成功/总数 | QPS | 平均 TTFT (ms) | P90 TTFT (ms) | 最大 TTFT (ms) | 平均 E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [首次不限速](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/orig43/terminal.png) | 64/64 | 0.7585 | 21071.3 | 27989.6 | 28046.9 | 21071.6 | 99420.98 | **12427.62** |
| [限速 0.7](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/rate43/terminal.png) | 64/64 | 0.2662 | 54199.2 | 63813.5 | 66538.7 | 54199.7 | 34891.98 | **4361.50** |
| [重排后不限速](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/hot43/terminal.png) | 64/64 | 0.8522 | 18754.7 | 18973.9 | 19035.9 | 18755.3 | 111693.72 | **13961.71** |
| [重排后独立输入](https://github.com/AkiYangDev/sglang/blob/958f76cb3603cc7cb56c390c3eb12d429bf6ce0a/hold43/terminal.png) | 64/64 | 0.8522 | 18753.2 | 18786.9 | 18838.2 | 18753.5 | 111695.25 | **13961.91** |

主测的 48 条首 token 与同一 DP16 服务并发 16 的重叠样本全部一致，与早期不同代码及算子配置的 CP16 对照有 45/48 和 46/48 一致。第二轮使用了新输入，无逐条对照。单 token 测试无法验证完整生成精度。

</details>