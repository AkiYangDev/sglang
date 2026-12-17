## Ascend 910C 单机 8 卡，128K 输入，输出 1 个 token，零前缀命中

**在平均 TTFT 小于 20 秒的测试中，单卡输入吞吐最高 3199.14 tok/s，平均 TTFT 9.61 秒。** 这轮并发 2、请求 8 条，TP16、CP16、DP1、EP16，每条按两段 65536 token 计算。单卡超过 10000 tok/s 的目标尚未达到。

按并发上限 16、请求数 64 的流程单独看，128K 整段不限速跑出 0.1848 QPS。向下截到一位小数后按 0.1 请求/秒复测，平均 TTFT 7.15 秒，单卡输入 1636.66 tok/s。限速轮的实际峰值并发为 3。低并发对照用更少的请求，成绩单列。

| 配置 | 设定请求/秒 | 实测 QPS | Mean TTFT (ms) | Mean E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) | 并发上限 / 实际峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CP16 · 64K 两段，并发 2 | 0 | 0.1953 | 9606.8 | 9607.3 | 25593.09 | **3199.14** | 2 / 2 |
| 128K 整段，并发 2 | 0 | 0.1851 | 10134.4 | 10134.8 | 24258.49 | **3032.31** | 2 / 2 |
| CP8 × DP2，并发 2 | 0 | 0.1745 | 11179.2 | 11179.4 | 22870.61 | **2858.83** | 2 / 2 |
| 128K 整段，限速 | 0.1 | 0.0999 | 7152.5 | 7152.9 | 13093.26 | **1636.66** | 16 / 3 |
| 64K 分块，不限速 | 0 | 0.1930 | 73200.4 | 73200.7 | 25298.01 | **3162.25** | 16 / 16 |
| 128K 整段，不限速 | 0 | 0.1848 | 76459.7 | 76460.1 | 24215.80 | **3026.97** | 16 / 16 |

实际峰值按客户端发出和结束时间逐条复算。并发上限 16 的各轮均为 64 条，另测并发 2、8 条。全部成功，0 失败。每条输入 131072、输出 1，服务端缓存命中 0。只生成 1 个 token，TPOT 不适用。



#### CP16 · 64K 两段，并发 2

[终端原始输出](h64/terminal.log) · [原始 CSV](h64/h64.stats.csv) · [逐请求时间戳](h64/h64.rows.csv) · [服务端分块和缓存](h64/prefill.csv)

![CP16 · 64K 两段，并发 2终端截图](h64/terminal.png)

### 先复测时延达标且吞吐最高的一组

两个终端在同一容器的复测包目录下执行。准备好 CANN 9.2、ATB、AISBench 3.1.0 和 [SGLang f009ce98](https://github.com/Ascend/sglang/commit/f009ce98cb55440a35375756a4e05fc311159e90)。将模型和源码路径改为本机目录。下面的启动脚本包含完整环境变量和启动参数。

终端一启动服务。

```bash
export SGLANG_PATH="$PWD/sglang" MODEL_PATH=/weights
bash start64.sh 2>&1 | tee service.log
```

看到 `The server is fired up`，终端二准备输入、预热 1 条并测试 8 条。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
python3 prepare_c2.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir h64
```

### 把一条输入从三段合成一段，效果如何

并发上限 16、请求数 64、请求速率 0。原配置将每次预填充的上限设为 65536，滑动窗口缓存占比为 0.46。服务端实际每条按 `65536 + 9600 + 55936` 处理。将上限提高到 131072、滑动窗口缓存占比改为 0.84 后，每条按 `131072` 处理。两轮不限速的单卡吞吐变化为 **-4.28%**。这里同时调整了两项配置，无法单独量化各自的影响。

复现原配置时，将启动脚本中的 `--chunked-prefill-size 131072` 和 `--swa-full-tokens-ratio 0.84` 分别改回 `65536`、`0.46`，重启服务，预热后执行 `ais_bench p128.py --mode perf --batch-size 16 --request-rate 0 --num-warmups 0 --debug --work-dir pbase`。

### 低并发对照

两轮各用相同的前 8 条样本，客户端并发 2，不限速，滑动窗口占比保持 0.84。只将每次预填充上限从 131072 降到 65536，实际分块从 `131072` 变成 `65536 + 65536`。单卡吞吐变化 **+5.50%**。两轮均在各自服务预热后执行，整段组还跑过并发 16 的两轮。

### 同时处理两条请求

保持 TP16、EP16 和相同的 8 条请求，将注意力从一个 CP16 组调整为两个 CP8 组。每组的预填充上限变为 32768，每个逻辑设备仍处理 4096 个查询位置。与 CP16 的两段配置相比，单卡吞吐变化 **-10.64%**。复测时将 `start64.sh` 换为 `start-dp2.sh`，正式轮输出目录改为 `dp2`。

## 复现并发 16 的基线和限速轮

### 终端一 · 启动服务

在有 CANN 9.2 B069.post2、ATB、torch 与 torch_npu 2.13、sgl_kernel_npu 2026.11.0.post4、AISBench 3.1.0 的容器内解压复测包。两个终端都进入解压目录，并将 `/weights` 改成 W4A8 权重目录。已有对应源码时直接设置 `SGLANG_PATH` 指向源码根目录。

```bash
set -eo pipefail
git init -q sglang
git -C sglang fetch --depth=1 https://github.com/Ascend/sglang.git f009ce98cb55440a35375756a4e05fc311159e90
git -C sglang checkout --detach FETCH_HEAD
export SGLANG_PATH="$PWD/sglang" MODEL_PATH=/weights
bash start.sh 2>&1 | tee service.log
```

<details>
<summary>展开完整的 start.sh</summary>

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
exec python3 -u -m sglang.launch_server \
 --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30128 \
 --tp-size 16 --ep-size 16 --attn-dp-size 1 --attn-cp-size 16 --enable-prefill-cp --cp-strategy interleave --enable-dp-lm-head \
 --page-size 128 --trust-remote-code --device npu --attention-backend dsv4 \
 --watchdog-timeout 1200 --max-running-requests 16 --mem-fraction-static 0.86 \
 --max-total-tokens 163840 --max-prefill-tokens 131072 --chunked-prefill-size 131072 --context-length 139264 \
 --disable-radix-cache --swa-full-tokens-ratio 0.84 --swa-prefix-tails 64 --disable-overlap-schedule --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
 --reasoning-parser deepseek-v4 --language-model-only \
 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
 --engram-config '{"placement":"cpu","replication":"per_node"}' --disable-shared-experts-fusion \
 --enable-metrics --enable-cache-report --disable-decode-cuda-graph --disable-prefill-cuda-graph
```

</details>

### 终端二 · 原生 AISBench

看到 `The server is fired up` 后执行。准备脚本只处理 [GSM8K](https://github.com/openai/grade-school-math) 数据和本地路径。正式发压和统计均由 AISBench 完成。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench p128.py --mode perf --batch-size 16 --request-rate 0 --num-warmups 0 --debug --work-dir pfull
ais_bench p128.py --mode perf --batch-size 16 --request-rate 0.1 --num-warmups 0 --debug --work-dir pfrate
python3 prepare_c2.py
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir pc2
```

最后两行是低并发对照。prepare_c2.py 取相同语料的前 8 条，保持请求数为并发的 4 倍。其他机器请根据不限速轮的 Request Throughput 重新确定限速值。结果表看下方 Common Metric 的 Input Token Throughput，除以 8 得到单卡输入吞吐。上方 PrefillTokenThroughput 是逐请求指标。

### 单独复测 64K 两段、并发 2

在终端一停止前一个服务，沿用刚才的路径变量，执行 `bash start64.sh 2>&1 | tee service64.log`。服务就绪后，终端二执行以下命令。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
python3 prepare_c2.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warm64
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir h64
```

### 这次测什么

- Ascend 910C × 8，16 个逻辑设备，CANN 9.2 B069.post2。DeepSeek-V4.1-Flash-1017 W4A8，[Ascend/sglang release/20261215 的 f009ce98](https://github.com/Ascend/sglang/commit/f009ce98cb55440a35375756a4e05fc311159e90)。
- 单机直接请求推理服务，输出长度设为 1，首 token 后即结束。这样能测出预填充开销，避免后续长解码占用资源。这里不测 P 到 D 的 KV 传输。单 token 请求的 TPOT 无定义。
- 关闭前缀缓存和投机解码，使用 64 条不同的 GSM8K 题目分别重复、截断。正文 131068 个 token，聊天模板增加 4 个。每条必须实际输入 131072、输出 1、缓存 0。额外预热 1 条，不计入正式轮。
- 物理卡输入吞吐 = 全场 Input Token Throughput ÷ 8。在每条 131072 token 的条件下，单卡 10000 tok/s 对应整机 80000 tok/s，即 0.61035 请求/秒。判断以实测完成速率为准。

### 怎么找满足时延约束的请求速率

1. 客户端并发上限 16，正式请求 64 条。先设 `--request-rate 0`，不限速发起请求，测整机基线 QPS。
2. 将 QPS 向下截到一位小数，保持并发和请求数不变复测。若平均 TTFT 已低于 20 秒，记录该点。若超标，先将速率减半，再在达标和超标两档之间二分，优先找平均 TTFT 在 16 秒左右的工作点。
3. 每轮都按完整时间窗口计分，保留首批、排队和收尾。检查成功数、输入输出长度以及缓存计数，再比较同一轮的时延和吞吐。

#### 64K 分块，不限速

[终端原始输出](pbase/terminal.log) · [原始 CSV](pbase/pbase.stats.csv) · [逐请求时间戳](pbase/pbase.rows.csv) · [服务端分块和缓存](pbase/prefill.csv)

![64K 分块，不限速终端截图](pbase/terminal.png)

#### 128K 整段，不限速

[终端原始输出](pfull/terminal.log) · [原始 CSV](pfull/pfull.stats.csv) · [逐请求时间戳](pfull/pfull.rows.csv) · [服务端分块和缓存](pfull/prefill.csv)

![128K 整段，不限速终端截图](pfull/terminal.png)

#### 128K 整段，限速

[终端原始输出](pfrate/terminal.log) · [原始 CSV](pfrate/pfrate.stats.csv) · [逐请求时间戳](pfrate/pfrate.rows.csv) · [服务端分块和缓存](pfrate/prefill.csv)

![128K 整段，限速终端截图](pfrate/terminal.png)

#### 128K 整段，并发 2

[终端原始输出](pc2/terminal.log) · [原始 CSV](pc2/pc2.stats.csv) · [逐请求时间戳](pc2/pc2.rows.csv) · [服务端分块和缓存](pc2/prefill.csv)

![128K 整段，并发 2终端截图](pc2/terminal.png)

#### CP8 × DP2，并发 2

[终端原始输出](dp2/terminal.log) · [原始 CSV](dp2/dp2.stats.csv) · [逐请求时间戳](dp2/dp2.rows.csv) · [服务端分块和缓存](dp2/prefill.csv)

![CP8 × DP2，并发 2终端截图](dp2/terminal.png)
