<a id="ais-stable-512"></a>

## 原生 AISBench 实测 · 纯 D 128K/1K，512 并发

**推荐用 8 个分词进程，每个 DP 最多同时跑 52 条，补批间隔设为 90 步。** 每轮正式测试发出 2048 条，全部成功。稳态 **Mean TPOT 18.66 ms**，整机输出 **18,847.07 tok/s**，单卡 **2,355.88 tok/s/卡**。两轮 Mean TPOT 都比 20 ms 低至少 1.32 ms。合并均值按稳态请求数加权，吞吐按两轮稳态总输出除以窗口总时长。

<a id="ais-command-512"></a>

### 原生 AISBench 完整测试命令

**首次运行**　先在[终端 1 启动服务](#ais-launch-512)，等服务就绪后，在[终端 2 生成数据并预热 448 条](#ais-warm-512)。预热全部成功后，留在同一目录执行下面的命令。

**已完成预热**　在包含 `prefix.jsonl` 的目录里直接执行。把 `/weights` 换成客户端能访问的模型目录。每执行一次就是一轮，512 并发、2048 条正式请求，预热不计入成绩。

```bash
export MODEL_PATH=/weights
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "${MODEL_PATH:-/weights}" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer stable_stage \
  --num-prompts 2048 --batch-size 512 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./ais-stable
```

看终端里 `stable` 阶段的 `TPOT` 行、`Average` 列和下方的 `Output Token Throughput`。结果保存在 `./ais-stable`。复测第二轮时保留服务和缓存，再执行一次上面的命令。

### 两轮稳态结果

单机 8 卡，DeepSeek-V4.1-Flash-1017，CANN 9.2.0 B062，[Ascend/sglang release/20261215 · 1633629b](https://github.com/Ascend/sglang/commit/1633629bb62eef364074aee22327bdd0563d9b0b)，AISBench 3.1.0。直接运行原生 `ais_bench`，不改服务端和客户端源码。每条请求输入 131072 个 token，输出 1024 个 token。输入文本完全相同，预热后正式请求的设备缓存平均命中 130944 个 token，占 99.902%。

| 轮次 | 稳态请求数 | Mean TTFT (ms) | Mean TPOT (ms) | P99 TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 1 轮 | 1535 | 7,985.8 | **18.7** | 29.6 | 27,088.1 | **18,903.52** | 2,362.94 |
| 第 2 轮 | 1536 | 7,885.6 | **18.6** | 30.1 | 26,962.4 | **18,791.00** | 2,348.87 |

终端显示到小数点后一位。按逐请求明细复算，两轮 Mean TPOT 分别为 18.67 和 18.65 ms。

**在其他机器复测**　推荐参数是 `--pp-max-micro-batch-size 52 --prefill-decode-interval 90`。希望给 TPOT 多留余量时，可改成 `--pp-max-micro-batch-size 46 --prefill-decode-interval 70`。后者实测一轮，稳态 Mean TPOT 18.17 ms，单卡 2,202.61 tok/s。两种配置都用上方的原生测试命令。

**怎么读这张表**　稳态 Mean TPOT 是首个 token 之后，每生成一个 token 的平均等待时间。20 ms 的目标看均值。稳态共 3071 条，其中 1061 条 TPOT ≥ 20 ms。TTFT 包含处理输入和排队时间，E2E 是请求从发出到收到最后一段回复的时间。

### AISBench 原始终端截图

以下是每轮原始结果段在终端回放的截图。上半部分看 `TPOT` 行的 `Average`，整机吞吐看下半部分的 `Output Token Throughput`。上半部分连写的 `OutputTokenThroughput` 是单请求指标。

**第 1 轮**　[终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/97d3420e241fd7955bc781dd64f1d34ab81440b9/stable.txt) · [查看大图](https://raw.githubusercontent.com/AkiYangDev/sglang/97d3420e241fd7955bc781dd64f1d34ab81440b9/stable.png) · [原生时延 CSV](https://raw.githubusercontent.com/AkiYangDev/sglang/97d3420e241fd7955bc781dd64f1d34ab81440b9/stabledata/prefix.csv) · [原生吞吐 JSON](https://raw.githubusercontent.com/AkiYangDev/sglang/97d3420e241fd7955bc781dd64f1d34ab81440b9/stabledata/prefix.json) · [逐请求复算汇总](https://raw.githubusercontent.com/AkiYangDev/sglang/97d3420e241fd7955bc781dd64f1d34ab81440b9/stabledata/verified.json)

![第 1 轮 AISBench stable 原始终端结果](https://raw.githubusercontent.com/AkiYangDev/sglang/97d3420e241fd7955bc781dd64f1d34ab81440b9/stable.png)

**第 2 轮**　[终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/dbe1115d78c24eb15a1b0947b82e1a39d3db8afc/stable.txt) · [查看大图](https://raw.githubusercontent.com/AkiYangDev/sglang/dbe1115d78c24eb15a1b0947b82e1a39d3db8afc/stable.png) · [原生时延 CSV](https://raw.githubusercontent.com/AkiYangDev/sglang/dbe1115d78c24eb15a1b0947b82e1a39d3db8afc/stabledata/prefix.csv) · [原生吞吐 JSON](https://raw.githubusercontent.com/AkiYangDev/sglang/dbe1115d78c24eb15a1b0947b82e1a39d3db8afc/stabledata/prefix.json) · [逐请求复算汇总](https://raw.githubusercontent.com/AkiYangDev/sglang/dbe1115d78c24eb15a1b0947b82e1a39d3db8afc/stabledata/verified.json)

![第 2 轮 AISBench stable 原始终端结果](https://raw.githubusercontent.com/AkiYangDev/sglang/dbe1115d78c24eb15a1b0947b82e1a39d3db8afc/stable.png)

### 怎么复现

在同一台机器开两个 Bash 终端，模型路径 `/weights` 换成本机目录。服务端需要空闲的 8 张卡和已安装 SGLang 依赖的环境。实测使用 ATB、torch 和 torch_npu 2.13.0、sgl_kernel_npu 2026.11.0.post4。客户端安装 AISBench 3.1.0，实测用独立容器、主机网络、`--shm-size=8g`。Docker 默认的 64 MiB 会让这份大数据集在发送前触发 `Bus error`。

<a id="ais-launch-512"></a>

### 终端 1 · 取源码并启动服务

首次运行先取这次测试的提交。最后一行应以 `1633629b` 开头。已有该版本源码的同事可以跳过这一步，终端 1 使用自己的仓库根目录。

```bash
git init -q "$HOME/sglang-dsv41-1633629b"
cd "$HOME/sglang-dsv41-1633629b"
git fetch --depth=1 https://github.com/Ascend/sglang.git 1633629bb62eef364074aee22327bdd0563d9b0b &&
git checkout --detach FETCH_HEAD &&
git rev-parse HEAD
```

**完整启动命令**　下面直接以每 DP 52 条启动。实测时先以 56 条启动，服务空闲时调整到 52 条，回读 8 个 DP 确认生效后再跑两轮。直接以 52 条冷启动尚未单独复测。

服务在前台运行。第一次加载权重、编译算子和捕获计算图需要几分钟。看到 `The server is fired up and ready to roll!` 后，保留这个终端，换到终端 2。

```bash
(
set -eo pipefail
cd "$HOME/sglang-dsv41-1633629b"
export MODEL_PATH=/weights
export SGLANG_PATH="$PWD/python"
mkdir -p "$PWD/cache"
driver=/usr/local/Ascend/driver/lib64
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_PATH":$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$PWD/cache" TRITON_CACHE_DIR="$PWD/cache"/triton TORCH_EXTENSIONS_DIR="$PWD/cache"/torch DG_JIT_CACHE_DIR="$PWD/cache"/deepgemm CANNBOTDSL_CACHE_DIR="$PWD/cache"/cannbotdsl SGLANG_DG_CACHE_DIR="$PWD/cache"/sgldg
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE

export HCCL_DETERMINISTIC=strict
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=600 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=400 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=2 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0 FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1 SGLANG_NPU_DIRECT_DSPARK_SPARSE=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048 DEEPEP_HCCL_BUFFSIZE=1800

python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30000 \
 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --tokenizer-worker-num 8 --pp-max-micro-batch-size 52 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --max-running-requests 448 --load-balance-method total_requests --swa-prefix-tails 16 --context-length 135168 --max-total-tokens 524288 --mem-fraction-static 0.84 \
 --max-prefill-tokens 131072 --chunked-prefill-size 32768 --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --prefill-decode-interval 90 --prefill-decode-interval-min-bs 2 \
 --speculative-algorithm DSPARK --speculative-moe-ascend-ops-config '{"decode":"low_latency"}' \
 --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 5 --speculative-dspark-block-size 4 \
 --cuda-graph-bs-decode 1 2 4 6 8 10 12 16 20 24 28 32 36 38 40 42 44 46 48 50 52 54 56 --watchdog-timeout 1800 --skip-server-warmup
)
```


<a id="ais-warm-512"></a>

### 终端 2 · 生成数据并预热一次

在空目录里执行。如果重测时已经有同一份 `prefix.jsonl`，可以跳过生成数据这一步。下面的 Python 只生成测试文本。固定种子生成 131066 个字母，默认问答模板再加 6 个 token。确认预热 448 条全部成功，InputTokens 最小值和最大值均为 131072，OutputTokens 均为 1024。保留服务和缓存。

```bash
export MODEL_PATH=/weights
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
curl -fsS http://127.0.0.1:30000/ready -o /dev/null -w 'HTTP %{http_code}\n' &&
python3 - <<'PY' &&
import json, random, string
text = " ".join(random.Random(100).choices(string.ascii_lowercase, k=131072 - 6))
row = json.dumps({"question": text, "answer": "", "max_tokens": 1024}) + "\n"
with open("prefix.jsonl", "x") as f:
    for _ in range(2048):
        f.write(row)
PY

ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "${MODEL_PATH:-/weights}" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer default_perf \
  --num-prompts 448 --batch-size 448 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./ais-warm
```

### 终端 2 · 正式测试

在预热目录执行。正式请求数为并发的 4 倍，`--request-rate 0` 表示不限速。预热不计入这 2048 条。

```bash
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "${MODEL_PATH:-/weights}" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer stable_stage \
  --num-prompts 2048 --batch-size 512 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./ais-stable
```

### 为什么是 2048 条请求，截图里数量却更少

`stable_stage` 从第二次达到 512 并发开始，到最后一次达到 512 并发结束，只选取这段时间内**发起**的请求。表中的稳态输出吞吐按选中请求的输出总数除以窗口时长计算。下表用整轮的第一条发出到最后一条完成计算，包含起步和排空时间。单卡值均用整机除以 8。

| 整轮复算 | 成功 / 失败 | 实际峰值并发 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 1 轮 | 2048 / 0 | 512 | 9,775.1 | 17.4 | 27,577.9 | 15,986.41 | 1,998.30 |
| 第 2 轮 | 2048 / 0 | 512 | 9,793.6 | 17.5 | 27,727.4 | 16,456.04 | 2,057.01 |

### 为什么选 52 条和 90 步

`--prefill-decode-interval` 控制一次 Prefill 后要跑多少步 Decode 才能再次补入请求。间隔短，空位能更快补上，但现有请求会更频繁地等新请求做 Prefill。间隔长，补批次数减少，空位也可能闲得更久。

- 固定每 DP 50 条。间隔从 70 缩到 42 步，稳态单卡从 2,273.94 降至 2,203.88 tok/s，Mean TPOT 从 18.85 升至 19.93 ms。
- 固定每 DP 56 条。间隔从 70 拉长到 90 步，稳态单卡从 2,308.55 升至 2,387.25 tok/s，但 Mean TPOT 仍有 19.87 ms，距 20 ms 太近。
- 保留 90 步，把上限降到 52 条。两轮合并稳态单卡 **2,355.88 tok/s**，整轮 **2,027.23 tok/s**。相比此前 50 条、70 步的两轮结果，分别提升 **3.6%** 和 **3.5%**。这里同时调了两个参数，收益不能单独算给补批间隔。

50 条、42 步与 56 条、90 步的对照各跑一轮。每轮都是 512 并发、2048 条请求，客户端命令、输入文本和模型版本不变。

### 把每个 DP 的上限调到 56，能追上 Bench Serving 吗？

**先看补批间隔固定为 70 步时的结果。** 每 DP 56 条时单卡稳态 2,308.55 tok/s，Mean TPOT 为 19.885 ms，距离 20 ms 仅剩约 0.12 ms。

以下几组使用同一个版本、同一份文本、同一条 AISBench 命令，固定 8 个分词进程。每轮 2048 条，峰值并发 512。多轮合并时用总输出除以总时长，时延按请求数加权。复测时沿用上面的完整命令，把服务端的 `--prefill-decode-interval` 改回 70，按表格设置 `--pp-max-micro-batch-size`。

| 每 DP 上限 | 轮数 | 稳态 Mean TTFT (ms) | 稳态 Mean TPOT (ms) | 稳态单卡 (tok/s/卡) | 整轮单卡 (tok/s/卡) | 整轮输出 / 验证次数 | 逐轮复算 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 40 | 2 | 14,765.5 | 17.34 | 2,017.20 | 1,739.41 | 3.54 | [第 1 轮](https://raw.githubusercontent.com/AkiYangDev/sglang/3a385fbfabcb485c5f0f2b2c90311f88f7011691/stabledata/verified.json) [截图](https://raw.githubusercontent.com/AkiYangDev/sglang/3a385fbfabcb485c5f0f2b2c90311f88f7011691/stable.png)、[第 2 轮](https://raw.githubusercontent.com/AkiYangDev/sglang/1803f350c60b404fd67972c2d520ab4e0e44fd4c/stabledata/verified.json) [截图](https://raw.githubusercontent.com/AkiYangDev/sglang/1803f350c60b404fd67972c2d520ab4e0e44fd4c/stable.png) |
| 46 | 1 | 10,865.1 | 18.17 | 2,202.61 | 1,890.72 | 3.55 | [第 1 轮](https://raw.githubusercontent.com/AkiYangDev/sglang/ce8cac84f1b1a04bc39060f84f0621ad63efe483/stabledata/verified.json) [截图](https://raw.githubusercontent.com/AkiYangDev/sglang/ce8cac84f1b1a04bc39060f84f0621ad63efe483/stable.png) |
| 50 | 2 | 8,890.6 | 18.85 | 2,273.94 | 1,958.21 | 3.54 | [第 1 轮](https://raw.githubusercontent.com/AkiYangDev/sglang/b826966e02379c1b2c034eebb5d9dab2912c9af8/stabledata/verified.json) [截图](https://raw.githubusercontent.com/AkiYangDev/sglang/b826966e02379c1b2c034eebb5d9dab2912c9af8/stable.png)、[第 2 轮](https://raw.githubusercontent.com/AkiYangDev/sglang/c07dfa28414ac3c7cd4387f79eda2f2632f1a156/stabledata/verified.json) [截图](https://raw.githubusercontent.com/AkiYangDev/sglang/c07dfa28414ac3c7cd4387f79eda2f2632f1a156/stable.png) |
| 56 | 1 | 6,280.2 | 19.88 | 2,308.55 | 2,032.42 | 3.56 | [第 1 轮](https://raw.githubusercontent.com/AkiYangDev/sglang/509d428fa424ce882c56034b1bf7cb66a5195579/stabledata/verified.json) [截图](https://raw.githubusercontent.com/AkiYangDev/sglang/509d428fa424ce882c56034b1bf7cb66a5195579/stable.png) |

相比每 DP 40 条，50 条配置把稳态单卡吞吐提高了 **12.7%**，整轮提高了 **12.6%**。

下方 Bench Serving 使用较早的 `f009ce98`，每 DP 56 条。它的 **2,804.47 tok/s/卡** 来自两个并发至少 410 的连续区间，分别长 52.6 秒和 57.1 秒。整轮为 **2,210.51 tok/s/卡**。AISBench 按 512 并发选取稳态请求，比较两种工具时先看整轮，能少受窗口选择影响。

Bench Serving 的 `generated-shared-prefix` 直接发送随机 token ID。AISBench 发的是带问答模板的固定文本，两边共用前缀的比例相同，内容不同。两轮 Bench Serving 共输出 4,194,304 个 token，服务端记录 1,043,385 次请求级验证，平均每次验证产出 4.02 个 token。上表同样用 `generation_tokens_total` 增量除以 `spec_verify_calls_total` 增量。这个比值能解释生成同样多的 token 要做多少次验证，不能当作严格草稿接受率。

**补批间隔为 70 步且同样限制到 56 条时，整轮差了 8.1%。** 按整轮时间分摊，AISBench 每秒完成约 4,573 次请求级验证，Bench Serving 约 4,399 次。前者每次验证平均产出 3.56 个 token，后者 4.02 个。把每秒验证次数乘以平均产出，再除以 8，就是各自的整轮单卡吞吐。两次测试的版本、输入和发送方式都不同，单凭这组数据无法断定验证产出的差异由哪一项造成。

### 为什么调整分词进程和每个 DP 的上限

`vllm_api_general_stream` 每次经 `/v1/completions` 发送整段文本。服务端要先把文本转成 token ID，才能查前缀缓存。即使设备缓存命中率很高，这一步仍然需要处理 128K 输入。下面 Bench Serving 的测试直接发送 token ID，工具对稳态的定义也不同。两者的吞吐请分别比较。

同一份模型、同一个接口做过一个小对照。保持 2 个分词进程，48 并发、只输出 1 个 token，按文本、ID、ID、文本的顺序各发一批。客户端预先构造好请求，发文本的两批平均耗时为 6.91 和 7.27 秒，发对应 ID 为 1.27 和 1.21 秒。这项对照只用来判断输入处理的影响，无法把全部差值归因于分词。它不计入上方 AISBench 成绩。

这次参考了[此前原生文本对照](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7676317997)。分词进程增加到 8 个，可以更快地给设备补充请求。每个 DP 同时在跑的请求过多时，生成单个 token 也可能变慢，所以保留 `--max-running-requests 448`，再用 `--pp-max-micro-batch-size 52` 控制每个分组的上限，8 组合计最多 416 条。客户端仍按 512 并发发压，其余请求排队。

本次只核验性能和请求长度，未做精度验收。AISBench 原生报告未给出全局平均接受长度和严格草稿接受率。两轮 52 条测试沿用同一服务和预热缓存，每轮执行一次正式命令。

---

## 纯 D 128K/1K · Bench Serving 对照

**Bench Serving 实测推荐用 `--max-running-requests 448`，每个 DP 保持默认的 56 条。** 8 个数据并行分组（DP）合计最多同时处理 448 条请求，其余请求排队。两组都满足 20 ms 要求，56 组稳态输出比 48 组高 11.92%，整轮输出高 2.37%。两轮合并 **22,435.76 tok/s**，每卡 **2,804.47 tok/s**。整轮 Mean TPOT **15.263 ms**，整轮输出 **17,684.08 tok/s**。两轮共 4096 条，失败 0 条。

Bench Serving 实测的服务端和客户端均使用 [Ascend/sglang release/20261215](https://github.com/Ascend/sglang/tree/release/20261215) 的 [f009ce98](https://github.com/Ascend/sglang/commit/f009ce98cb55440a35375756a4e05fc311159e90)，不改代码。单机 8 卡，DeepSeek-V4.1-Flash-1017，CANN 9.2.0 B062。每条请求输入 131072 个 token，输出 1024 个 token，输入前缀完全相同。客户端并发 512，每轮正式请求 2048 条，正好是并发的 4 倍。

### Bench Serving 实测结果

| 轮次 | 整轮 Mean TPOT (ms) | 稳态 Mean TPOT 上界 (ms) | 稳态整机 (tok/s) | 稳态单卡 (tok/s/卡) | 整轮整机 (tok/s) | 成功 / 失败 |
|---|---:|---:|---:|---:|---:|---:|
| 第 1 轮 | 15.457 | ≤ 18.351 | **22,377.54** | 2,797.19 | 17,265.34 | 2048 / 0 |
| 第 2 轮 | 15.069 | ≤ 17.520 | **22,489.36** | 2,811.17 | 18,123.64 | 2048 / 0 |

**20 ms 看哪一列？**　TPOT 表示收到首个 token 之后，平均每生成一个 token 要等多久。终端显示的 Mean TPOT 是整轮平均值。原生稳态报告给出吞吐和完成数，没有单独打印窗口内的平均 TPOT。表中带 ≤ 的数是用原生结果算出的保守上界。即使按这个上界，两轮窗口内完成请求的平均 TPOT 也都低于 20 ms。单条请求仍可能超过 20 ms。[直接看启动和测试命令](#run-native)


### 推荐配置的结果截图

以下是每一轮原始结果在终端回放的截图。上半部分 `Serving Benchmark Result` 看整轮 Mean TPOT，下半部分 `Steady-State Result` 看稳态 Output token throughput。吞吐都取输出 token 数，不用带 `Peak` 的瞬时峰值。

| 第 1 轮 · [终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native56/round1/Native56-round1.txt) · [查看大图](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native56/round1/Native56-round1.png) | 第 2 轮 · [终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native56/round2/Native56-round2.txt) · [查看大图](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native56/round2/Native56-round2.png) |
|:---:|:---:|
| ![每 DP 上限 56，第 1 轮结果](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native56/round1/Native56-round1.png) | ![每 DP 上限 56，第 2 轮结果](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native56/round2/Native56-round2.png) |



[逐轮数据 CSV](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results.csv) · [全部终端原文和截图](https://github.com/AkiYangDev/sglang/tree/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results)

<a id="run-native"></a>

## 1. 在另一台机器复现

同一台空闲八卡机器，同一个容器开两个 Bash 终端。把两处 `/weights` 都换成本机的 DeepSeek-V4.1-Flash-1017 权重目录。容器需要先装好 SGLang 的依赖。实测使用 CANN 9.2.0 B062、ATB、torch 和 torch_npu 2.13.0、sgl_kernel_npu 2026.11.0.post4。

### 终端 1 · 取源码并启动服务

首次运行先取这次测试的提交。最后一行应以 `f009ce98` 开头。已有该版本源码的同事可以跳过这一步，后面两个终端都进入自己的仓库根目录。

```bash
git init -q "$HOME/sglang-dsv41-f009ce98"
cd "$HOME/sglang-dsv41-f009ce98"
git fetch --depth=1 https://github.com/Ascend/sglang.git f009ce98cb55440a35375756a4e05fc311159e90 &&
git checkout --detach FETCH_HEAD &&
git rev-parse HEAD
```

**完整启动命令**　服务在前台运行。第一次加载权重、编译算子和捕获计算图需要几分钟。看到 `The server is fired up and ready to roll!` 后，保留这个终端，换到终端 2。

```bash
(
set -eo pipefail
cd "$HOME/sglang-dsv41-f009ce98"
export MODEL_PATH=/weights
export SGLANG_PATH="$PWD/python"
mkdir -p "$PWD/cache"
driver=/usr/local/Ascend/driver/lib64
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_PATH":$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$PWD/cache" TRITON_CACHE_DIR="$PWD/cache"/triton TORCH_EXTENSIONS_DIR="$PWD/cache"/torch DG_JIT_CACHE_DIR="$PWD/cache"/deepgemm CANNBOTDSL_CACHE_DIR="$PWD/cache"/cannbotdsl SGLANG_DG_CACHE_DIR="$PWD/cache"/sgldg
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE

export HCCL_DETERMINISTIC=strict
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=600 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=400 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=2 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0 FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1 SGLANG_NPU_DIRECT_DSPARK_SPARSE=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048 DEEPEP_HCCL_BUFFSIZE=1800

python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30000 \
 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --tokenizer-worker-num 2 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --max-running-requests 448 --load-balance-method total_requests --swa-prefix-tails 16 --context-length 135168 --max-total-tokens 524288 --mem-fraction-static 0.84 \
 --max-prefill-tokens 131072 --chunked-prefill-size 32768 --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --prefill-decode-interval 70 --prefill-decode-interval-min-bs 2 \
 --speculative-algorithm DSPARK --speculative-moe-ascend-ops-config '{"decode":"low_latency"}' \
 --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 5 --speculative-dspark-block-size 4 \
 --cuda-graph-bs-decode 1 2 4 6 8 10 12 16 20 24 28 32 36 38 40 42 44 46 48 50 52 54 56 --watchdog-timeout 1800 --skip-server-warmup
)
```

### 终端 2 · 直接运行原生 Bench Serving

复制下面整段。先检查服务返回 `HTTP 200`，再预热一次，接着跑两轮正式测试。前 16 条短请求和 448 条完整预热请求都不计分。正式轮每轮 2048 条，预热数为 0。

```bash
(
set -eo pipefail
cd "$HOME/sglang-dsv41-f009ce98"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export MODEL_PATH=/weights PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 no_proxy=127.0.0.1,localhost
unset SGLANG_IS_IN_CI http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
url=http://127.0.0.1:30000
curl -fsS "$url/ready" -o /dev/null -w "HTTP %{http_code}\n"
dir=$(mktemp -d "$PWD/bench.XXXXXX")
echo "Results: $dir"

# 预热，只做一次
out="$dir/warm"
mkdir "$out"
python3 -m sglang.benchmark.steady_state_serving \
    --steady-state-concurrency-ratio 0.8 --steady-state-output-file "$out/steady.jsonl" \
    --backend sglang --host 127.0.0.1 --port 30000 \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" --served-model-name dsv4 \
    --dataset-name generated-shared-prefix --gsp-num-groups 1 \
    --gsp-prompts-per-group 448 --gsp-system-prompt-len 131072 \
    --gsp-question-len 0 --gsp-output-len 1024 --gsp-range-ratio 1.0 \
    --num-prompts 448 --max-concurrency 512 --request-rate inf \
    --warmup-requests 16 --seed 100 --temperature 0 \
    --tokenize-prompt --cache-report --output-details \
    --output-file "$out/result.jsonl" 2>&1 | tee "$out/terminal.log"

# 正式测试，每轮 2048 条
for round in 1 2; do
  out="$dir/round$round"
  mkdir "$out"
  echo "===== round $round ====="
  python3 -m sglang.benchmark.steady_state_serving \
    --steady-state-concurrency-ratio 0.8 --steady-state-output-file "$out/steady.jsonl" \
    --backend sglang --host 127.0.0.1 --port 30000 \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" --served-model-name dsv4 \
    --dataset-name generated-shared-prefix --gsp-num-groups 1 \
    --gsp-prompts-per-group 2048 --gsp-system-prompt-len 131072 \
    --gsp-question-len 0 --gsp-output-len 1024 --gsp-range-ratio 1.0 \
    --num-prompts 2048 --max-concurrency 512 --request-rate inf \
    --warmup-requests 0 --seed 100 --temperature 0 \
    --tokenize-prompt --cache-report --output-details \
    --output-file "$out/result.jsonl" 2>&1 | tee "$out/terminal.log"
done
)
```

屏幕会打印三份报告，跳过第一份预热。结果保存在 `Results` 打印的目录中，`round1` 和 `round2` 各有一份原始终端输出 `terminal.log`、整轮数据 `result.jsonl` 和稳态数据 `steady.jsonl`。



## 2. 两组对照和每轮详细数据

同一台机器，TP8、Attention DP8、EP8，开启 DSpark。DP 是数据并行，这里共有 8 个 DP。客户端的 512 条并发包含排队请求。服务端设置 `--max-running-requests 448`，默认每个 DP 最多 56 条。另一个配置用 `--pp-max-micro-batch-size 48`，每个 DP 最多 48 条。两组的服务端同时运行上限分别是 448 和 384。

| 每 DP 上限 | 稳态整机 (tok/s) | 稳态单卡 (tok/s/卡) | 整轮 Mean TPOT (ms) | 整轮整机 (tok/s) | 整轮单卡 (tok/s/卡) | 两轮稳态判定 |
|---|---:|---:|---:|---:|---:|---|
| 56 | 22,435.76 | 2,804.47 | 15.263 | 17,684.08 | 2,210.51 | 达标 |
| 48 | 20,046.26 | 2,505.78 | 14.890 | 17,274.08 | 2,159.26 | 达标 |

每个 DP 上限 56 相比 48，稳态输出 **+11.92%**，整轮输出 **+2.37%**。两轮合并吞吐按两个窗口的输出总量除以窗口总时长计算，整轮吞吐则使用两轮完整时长，单卡值用整机除以 8。各轮窗口长短有差异，建议同时看整轮结果。

### 每轮端到端指标

下面各项时延均为整轮指标。TTFT 是收到首个 token 的时间，TPOT 是首个 token 之后每个输出 token 的平均耗时，E2E 是请求从发出到结束的总耗时。

| 上限 / 轮次 | Mean TTFT (ms) | Mean TPOT (ms) | P95 TPOT (ms) | Mean E2E (ms) | Mean ITL (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) | AL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 56 / 1 | 10,090.23 | 15.457 | 19.220 | 25,903.20 | 15.457 | 17,265.34 | 2,158.17 | 3.991 |
| 56 / 2 | 9,799.57 | 15.069 | 17.615 | 25,215.08 | 15.069 | 18,123.64 | 2,265.46 | 4.050 |
| 48 / 1 | 11,094.85 | 15.151 | 18.298 | 26,594.28 | 15.151 | 17,009.50 | 2,126.19 | 3.980 |
| 48 / 2 | 10,685.39 | 14.628 | 17.256 | 25,650.22 | 14.628 | 17,547.02 | 2,193.38 | 3.959 |

### 原生稳态窗口

客户端以并发峰值的 80% 为门槛。实测峰值 512，取并发至少为 410 的最长连续区间。整轮报告里按秒计算的 `Peak concurrent requests` 可能超过 512，稳态选窗按请求实际起止时间计算。

| 上限 / 轮次 | 窗口时长 (s) | 窗口内完成数 | Mean TPOT 上界 (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|
| 56 / 1 | 52.56 | 1101 | ≤ 18.351 | 22,377.54 | 2,797.19 |
| 56 / 2 | 57.09 | 1173 | ≤ 17.520 | 22,489.36 | 2,811.17 |
| 48 / 1 | 98.48 | 1639 | ≤ 16.483 | 18,868.34 | 2,358.54 |
| 48 / 2 | 64.65 | 1310 | ≤ 16.497 | 21,840.71 | 2,730.09 |

<details>
<summary>怎么算稳态 TPOT 上界，怎么在自己的机器上核对</summary>

原生 [serving.py](https://github.com/Ascend/sglang/blob/f009ce98cb55440a35375756a4e05fc311159e90/python/sglang/benchmark/serving.py#L1289-L1294) 保存了全部成功请求的 Mean TPOT 和总体标准差。[steady_state.py](https://github.com/Ascend/sglang/blob/f009ce98cb55440a35375756a4e05fc311159e90/python/sglang/benchmark/steady_state.py#L205-L212) 给出窗口内完成的请求数，包括窗口开始前就已发出、在窗口内结束的请求。

设整轮有 N 条请求，Mean TPOT 为 μ、总体标准差为 σ。窗口内完成了 K 条。无论窗口包含哪 K 条，这 K 条的均值都不超过 `μ + σ × sqrt((N - K) / K)`。把整轮分成窗口内外两组，组间方差不超过整体方差，就能得到这个上界。该方法不需要知道每条请求的时间戳。

例如第 1 轮 N = 2048，K = 1101，μ = 15.457446 ms，σ = 3.119960 ms。代入原始数值，向上取到 0.001 ms，得到 **≤ 18.351 ms**。若上界达到或超过 20 ms，仅凭这份报告无法判定稳态均值是否达标。

自己复测时，从 `result.jsonl` 读取 `completed`、`mean_tpot_ms`、`std_tpot_ms`，分别对应 N、μ 和 σ。从 `steady.jsonl` 读取 `completed` 作为 K。原始数值可在上方每轮数据 CSV 中查看。

</details>

<details>
<summary>对照组 · 每个 DP 上限 48 的完整启动命令</summary>

先停终端 1 的服务，等 8 张卡空闲后执行下面的启动命令。终端 2 的命令与上面完全相同。

```bash
(
set -eo pipefail
cd "$HOME/sglang-dsv41-f009ce98"
export MODEL_PATH=/weights
export SGLANG_PATH="$PWD/python"
mkdir -p "$PWD/cache"
driver=/usr/local/Ascend/driver/lib64
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_PATH":$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$PWD/cache" TRITON_CACHE_DIR="$PWD/cache"/triton TORCH_EXTENSIONS_DIR="$PWD/cache"/torch DG_JIT_CACHE_DIR="$PWD/cache"/deepgemm CANNBOTDSL_CACHE_DIR="$PWD/cache"/cannbotdsl SGLANG_DG_CACHE_DIR="$PWD/cache"/sgldg
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE

export HCCL_DETERMINISTIC=strict
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=600 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=400 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=2 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0 FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1 SGLANG_NPU_DIRECT_DSPARK_SPARSE=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048 DEEPEP_HCCL_BUFFSIZE=1800

python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name dsv4 --host 127.0.0.1 --port 30000 \
 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --tokenizer-worker-num 2 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --max-running-requests 448 --pp-max-micro-batch-size 48 --load-balance-method total_requests --swa-prefix-tails 16 --context-length 135168 --max-total-tokens 524288 --mem-fraction-static 0.84 \
 --max-prefill-tokens 131072 --chunked-prefill-size 32768 --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --prefill-decode-interval 70 --prefill-decode-interval-min-bs 2 \
 --speculative-algorithm DSPARK --speculative-moe-ascend-ops-config '{"decode":"low_latency"}' \
 --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 5 --speculative-dspark-block-size 4 \
 --cuda-graph-bs-decode 1 2 4 6 8 10 12 16 20 24 28 32 36 38 40 42 44 46 48 50 52 54 56 --watchdog-timeout 1800 --skip-server-warmup
)
```

</details>

### 对照组结果截图（每个 DP 最多 48 条）

| 第 1 轮 · [终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native48/round1/Native48-round1.txt) · [查看大图](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native48/round1/Native48-round1.png) | 第 2 轮 · [终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native48/round2/Native48-round2.txt) · [查看大图](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native48/round2/Native48-round2.png) |
|:---:|:---:|
| ![每 DP 上限 48，第 1 轮结果](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native48/round1/Native48-round1.png) | ![每 DP 上限 48，第 2 轮结果](https://raw.githubusercontent.com/AkiYangDev/sglang/4c47b46d239963b3cd9e26e79936cac3ecdbeef8/results/Native48/round2/Native48-round2.png) |

### 测试条件

- 这里用完整共享前缀模拟纯 D。原生 `generated-shared-prefix` 生成一组固定 token ID，seed 为 100，temperature 为 0，发压速率为 inf。每条输入 131072，输出 1024。每轮成功 2048 条，输出 2,097,152 个 token。
- 每个请求共享全部输入，设备缓存实际命中 130944 个 token。最后一页 128 个 token 重算，实测命中率 99.902%。TTFT 含排队和少量重算时间。
- AL 是每次投机验证平均接受的长度，取终端 `Accept length`，来源是服务端首个内部状态。全局严格草稿接受率未采集到（NOT_OBSERVED）。
- 服务端和客户端都从同一份上游源码运行，已核对 `python/` 下 7175 个文件和链接。先跑 48，服务空闲后把每个 DP 上限改到 56，确认 8 个 DP 的值再发压。上面的独立启动命令分别设置为 48 和默认值 56。
- 启动前有 4 张卡上报过 `ACSQ_check_fail`，没有复位。以上数据只反映本机这次性能测试，未验证模型精度。


---

<details>
<summary>历史 AISBench 资料 · 旧版 3072 条，复测本次配置请跳过</summary>

## 历史 AISBench 固定 ID 对照

以下内容保留旧版 AISBench 实测及原始命令，当时每轮 3072 条，超过本次 4 倍上限，不参与本次验收。复测请用上方第 1、2 节。[固定 ID 复测步骤](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/README.md)

| 正式轮次 | 成功 / 失败 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) | AL | 严格接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [第一轮](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/device512-terminal.txt) | 3072 / 0 | 5,422.55 | 16.609 | 22,413.77 | 20,719.53 | 2,589.94 | 4.3030 | 81.34% |
| [第二轮](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/repeat512-terminal.txt) | 3072 / 0 | 5,410.35 | 16.361 | 22,147.43 | 21,071.31 | 2,633.91 | 4.3154 | 81.65% |
| **合计** | **6144 / 0** | **5,416.45** | **16.485** | **22,280.60** | **20,893.94** | **2,611.74** | **4.3092** | **81.49%** |

两轮均满足平均 TPOT < 20 ms，仍有 46/6144 条达到或超过 20 ms。合并吞吐按总输出 token 数除以两轮总耗时计算，单卡再除以 8。AL 是平均接受长度，严格接受率用接受的草稿 token 总数除以提议总数。**精度仍需验证**，F 和 H 的 8 条短输出抽检有 3 条不同。[逐轮指标](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/metrics.json) · [输出对照](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/output-comparison.json) · [历史复测包](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/pure-D-H.zip)

H 比同条件下的原分支 F 提高 **14.74%**。使用 AISBench 原生文本输入时，[M 组的 1,896.37 tok/s/卡](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7676656498) 最高。文本路径包含分词开销，两组分别比较。

### 历史固定 ID 终端截图

**第一轮 · 3072 条**

[![H 第一轮 AISBench 原始终端](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/device512.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/device512.png)

**第二轮 · 3072 条**

[![H 第二轮 AISBench 原始终端](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/repeat512.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/repeat512.png)

---

## 原生 AISBench 怎么跑纯 D，512 并发

**已有服务，从第 1 步开始。** 同一个 Bash 终端依次完成环境检查、准备数据、预热、正式测试。客户端只需已安装的 AISBench 3.1.0 和 Python，不用下载测试包、装插件或改源码。已经预热过且保留了数据文件和环境变量，直接看第 4 步。

**M 组追求文本吞吐，优先复测每卡上限 48，分词进程 8。** 同一热服务两轮 Mean TPOT 均低于 20 ms。合并后整机 **15,170.99 tok/s**，单卡 **1,896.37 tok/s/卡**，Mean TTFT 11,478.64 ms、Mean TPOT 19.767 ms、Mean E2E 31,700.02 ms。共 6144 条、失败 0，39.89% 的请求 TPOT ≥ 20 ms。

[48 条复测、截图与草稿诊断](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7676656498) · [48 条启动参数](https://github.com/AkiYangDev/sglang/blob/3a880773f0d6f910bc2d49a9963b66f8d042d083/serve-M.sh)

**需要更多时延余量，选 K，每卡上限 44。** 该组两轮合并 14,104.62 tok/s，Mean TPOT 19.297 ms。上限改为 48 后，吞吐高 7.56%，时延更接近门槛。第二轮 Mean TPOT 为 19.890 ms，距门槛只剩 0.110 ms。两组客户端均为 512 并发，关闭 EPLB，无静态专家布局。

[优化对照、逐轮截图与时延分布](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7676317997) · [J 启动脚本](https://github.com/AkiYangDev/sglang/blob/5648da974b838ebdf9293ac56d41bd66c77d515c/serve-J.sh) · [K 启动脚本](https://github.com/AkiYangDev/sglang/blob/5648da974b838ebdf9293ac56d41bd66c77d515c/serve-K.sh) · [复测说明](https://github.com/AkiYangDev/sglang/tree/5648da974b838ebdf9293ac56d41bd66c77d515c)

> **先选服务端版本。** 无需额外 PR 时，沿用下方 F 组原分支启动步骤。上面的吞吐来自加了 [PR #1574](https://github.com/Ascend/sglang/pull/1574) 的服务，F 尚未测这套原生文本负载。#1574 的短输出抽检仍有差异，精度待验证。历史固定 token ID 的 20,893.94 tok/s 使用不同输入路径，单列在后面。

**已预热，直接运行原生 CLI。** 这与第 4 步的压测命令相同。需要核验缓存时用第 4 步带前后计数器的版本。

```bash
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "$MODEL_PATH" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer default_perf \
  --num-prompts 3072 --batch-size 512 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./formal
```

<details>
<summary>还没起服务？在另一个终端启动 F，已有服务请跳过</summary>

准备单机 8 卡、CANN 9.2.0、模型权重及装好依赖的上述 SGLang 源码。以下只取[服务端脚本](https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/serve-F.sh)。第二个路径选仓库下的 python 目录，启动后保持此终端打开。

```bash
work=$(mktemp -d) &&
cd "$work" &&
curl -fL 'https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/serve-F.sh' -o serve-F.sh &&
echo 'd1513c95256d699e1970f5982bb560bd06e70b79f34000985c8b0cb89779c101  serve-F.sh' | sha256sum -c - &&
read -r -p '模型权重目录绝对路径 ' MODEL_PATH &&
read -r -p 'SGLang 源码中的 python 目录绝对路径 ' SGLANG_PATH &&
export MODEL_PATH SGLANG_PATH &&
bash serve-F.sh
```

服务参数为 TP8、Attention DP8、EP8、DSPARK，关闭 EPLB，不加载静态专家布局。开启前缀缓存，page size 128，最大运行请求数 448，prefill-decode-interval 70，开启 metrics 和 cache report。DP 由服务端配置，客户端无需传 `--dp 8`。

</details>

### 1. 检查服务，指定分词器

本次用 Python 3.12，客户端和服务共享本机网络。跨机时请统一替换地址和端口，确保服务允许访问。输入**客户端能读取**的同版本模型目录。任何一步报错先停下排查。

```bash
command -v ais_bench &&
curl -fsS --noproxy '*' http://127.0.0.1:30000/server_info -o /dev/null &&
read -r -p '客户端模型目录绝对路径 ' MODEL_PATH &&
test -r "$MODEL_PATH/tokenizer.json" &&
export MODEL_PATH &&
work=$(mktemp -d "$HOME/ais-native.XXXXXX") &&
cd "$work" && pwd
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
```

<details>
<summary>本次用的客户端线程设置和 ARM 上 libgomp 加载报错的处理</summary>

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
if [ -f /usr/lib/aarch64-linux-gnu/libgomp.so.1 ]; then
  export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}
fi
```

</details>

### 2. 生成一份 128K 输入，所有请求共用

这段 Python 只写 JSONL 文件，不发请求。每行是一模一样的合成文本，方便复用前缀缓存。文件约 769 MiB，另给输出留出数 GB。

```bash
python3 - <<'PY'
import json, random, string
text = " ".join(random.Random(100).choices(string.ascii_lowercase, k=131072 - 6))
row = json.dumps({"question": text, "answer": "", "max_tokens": 1024}) + "\n"
with open("prefix.jsonl", "w") as f:
    for _ in range(3072):
        f.write(row)
PY
```

**为什么减 6？** 当前问答模板会加上 `Question: ` 和 `\nAnswer: `。本机两条探针用 131072 个空格分隔的字母时，实际输入都是 131078 token。减 6 后才是 131072。换版本要重新检查。可以先把下一步两处 448 改成 2，目录改为 `./probe` 看长度，再做完整预热。

### 3. 预热一次，不计分

```bash
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "$MODEL_PATH" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer default_perf \
  --num-prompts 448 --batch-size 448 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./warm
```

等命令结束。确认 448 条成功、失败 0 条，`InputTokens` 最小值和最大值均为 131072，`OutputTokens` 均为 1024。如果长度有偏差，按差值调整第 2 步的字母数并重新预热。保持服务运行，不清缓存。

### 4. 正式测试

```bash
curl -fsS --noproxy '*' http://127.0.0.1:30000/metrics > before.prom &&
ais_bench --mode perf --debug \
  --models vllm_api_general_stream --model-name dsv4 \
  --host-ip 127.0.0.1 --host-port 30000 --path "$MODEL_PATH" \
  --custom-dataset-path "$PWD/prefix.jsonl" --summarizer default_perf \
  --num-prompts 3072 --batch-size 512 --request-rate 0 \
  --max-out-len 1024 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true}' \
  --work-dir ./formal &&
curl -fsS --noproxy '*' http://127.0.0.1:30000/metrics > after.prom
```

两次 curl 保存计数器，方便检查缓存。中间是完整压测命令。内置的 `vllm_api_general_stream` 通过兼容的流式 `/v1/completions` 访问 SGLang。

- 请求总数 3072，客户端并发上限 512，速率 0 表示不限速。服务端最多同时运行 448 条，其余可能排队。
- 已单独预热，因此 `--num-warmups 0`。同一热服务复测只重复第 4 步，换一个输出目录并另存两份快照。重启服务后重新预热。

## 怎样判断这轮合格？

1. 确认 3072 条成功、0 失败，`Max Concurrency` 达到 512，输入输出最小值和最大值符合第 3 步要求。
2. 看 `TPOT` 行的 `Average` 列，要求 **严格小于 20 ms**。每条请求用首 token 到末 token 的时间除以 1023，再对全部请求求均值。TTFT 是首 token 等待时间，E2EL 是整条请求耗时。
3. 整机吞吐读下方汇总表的 **Output Token Throughput**，单卡除以 8。上表的 OutputTokenThroughput 是逐请求指标，Total Token Throughput 还包含缓存输入。
4. 核对缓存。测试期间独占服务，执行下面的命令，四行都应显示 OK。

```bash
python3 - <<'PY'
def total(file, name):
    with open(file) as f:
        return sum(int(float(s.split()[-1])) for s in f
                   if s.startswith("sglang:" + name + "_total{"))

for name, expected in [("num_requests", 3072), ("prompt_tokens", 3072*131072),
                       ("generation_tokens", 3072*1024), ("cached_tokens", 3072*130944)]:
    actual = total("after.prom", name) - total("before.prom", name)
    print(name, actual, "expected", expected, "OK" if actual == expected else "CHECK")
PY
```

**100% 指所有请求都复用共同前缀。** 本配置每页 128 token，最后一页仍需计算。每条复用 130944、计算 128，按 token 算命中率为 99.9023%。快照只能核对总量。还应按正式时间段检查各 DP 的 `Prefill batch` 日志，新增 n 条时应有 `#cached-token = n × 130944`、`#new-token = n × 128`。

## 优化前的原生文本基线 · H 服务，单轮

| 成功 / 失败 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|
| 3072 / 0 | 43,209.48 | **13.713** | 57,237.89 | **8,776.03** | 1,097.00 |

- 正式窗口 358.445 秒，输出 3,145,728 token。客户端平均在途 490.55 条，峰值 512。204 条请求 TPOT ≥ 20 ms。均值达标，首 token 等待时间仍然较长。
- 逐条检查输入 131072、输出 1024。缓存增量 402,259,968，8 个 DP 的批日志合计覆盖 3072 条，全部符合上面的比例。未采到逐请求 AL 和严格草稿接受率，均记为 `NOT_OBSERVED`。
- [正式命令](https://github.com/AkiYangDev/sglang/blob/5555a06b94222a87cf0642016dfe889f4b45d9eb/native-formal-command.txt) · [原始终端表](https://github.com/AkiYangDev/sglang/blob/5555a06b94222a87cf0642016dfe889f4b45d9eb/native-formal-terminal.txt) · [终端截图](https://github.com/AkiYangDev/sglang/blob/5555a06b94222a87cf0642016dfe889f4b45d9eb/native-formal.png) · [明细复算与缓存核验](https://github.com/AkiYangDev/sglang/blob/5555a06b94222a87cf0642016dfe889f4b45d9eb/native-formal-audit.json) · [预热表](https://github.com/AkiYangDev/sglang/blob/5555a06b94222a87cf0642016dfe889f4b45d9eb/native-warm-terminal.txt) · [预热截图](https://github.com/AkiYangDev/sglang/blob/5555a06b94222a87cf0642016dfe889f4b45d9eb/native-warm.png)

截图为终端回显保存的命令和原始表格后截取。上表用 AISBench 请求时间点复算，终端延迟显示到小数点后一位。预热前做过两条长度探针，预热不计入正式窗口。

## 旧测试包多做了什么？

**日常验证用上面的原生命令。** 若要复现历史 F/H 成绩或逐条检查投机计数，再用[固定 ID 操作指南](https://github.com/AkiYangDev/sglang/blob/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/README.md)和[旧包](https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D-cli.zip)。

| 环节 | 原生文本方案 | 固定 ID 测试包 |
|---|---|---|
| 数据 | 本地生成 JSONL，服务端对文本分词 | [prepare.py](https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/prepare.py) 用种子 100 从 `range(129280)` 抽 131072 个 ID，生成样本索引和配置 |
| 请求 | 内置流式模型配置 | [ais_token_ids.py](https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/ais_token_ids.py) 直接发送 ID，保留缓存和投机字段 |
| 预热 | 448 条由服务自动分配 | [warm.py](https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/warm.py) 先对 8 个 DP 各发两轮 32 token 短请求，第二轮检查各自缓存，再做 448 条预热 |
| 核验 | 请求长度、服务计数器和批日志 | 逐条检查缓存，统计平均接受长度 AL 和严格接受率（正确草稿数除以提出草稿数） |

两者都用 AISBench 性能计算器。输入内容、传输和预热方式均不同，无法把吞吐差距单独归因于分词或工具开销。旧成绩来自配置文件入口，后续展开版 CLI 另做过 3072 条请求核验，未并入历史统计。该版本加 `--dry-run` 仍可能发请求，查看参数请用 `--help`。

## 历史对照 · 固定 token ID

| 并发 512，各两轮 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡 (tok/s/卡) | AL | 严格接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F · 原分支 | 6,020.29 | 19.158 | 25,618.56 | 18,210.19 | 2,276.27 | 4.3083 | 81.47% |
| H · 加 #1574 | 5,416.45 | 16.485 | 22,280.60 | 20,893.94 | 2,611.74 | 4.3092 | 81.49% |

F 和 H 各 6144 条，失败 0。H 吞吐高 14.74%，精度仍待验证。F 虽然平均值达标，仍有 3121 条 TPOT ≥ 20 ms。下方按组保留命令、截图、profiling 和其他并发记录。

<details>
<summary>F 组两轮成绩、原始截图和 profiling</summary>

**直接使用目标分支的 `c5b9a8f3`，无需手动合入任何 PR。** 该提交已包含 [#1571](https://github.com/Ascend/sglang/pull/1571) 的交错 CP Prefill 修复。F 组两轮运行时均为 `attn_cp_size=1`，未开启交错 CP Prefill，也未应用 #1574 的纯 D 优化。

**首轮整机输出 18,253.74 tok/s，单卡 2,281.72 tok/s，Mean TPOT 19.199 ms。** 3072 条全部成功，Mean TTFT 6,052.53 ms，Mean E2E 25,693.55 ms。CANN 9.2.0，使用 [Ascend/sglang · release/20261215 · c5b9a8f3](https://github.com/Ascend/sglang/commit/c5b9a8f3641f29042ac182c0427de5c7bbc9279f) 原始代码，无静态专家布局，关闭 EPLB。

[下载固定 ID 复测包](https://raw.githubusercontent.com/AkiYangDev/sglang/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D-cli.zip) · [服务端脚本](https://github.com/AkiYangDev/sglang/blob/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/serve-F.sh) · [完整命令](https://github.com/AkiYangDev/sglang/blob/237759fc62947b03bb15ed9b01ad58859c6eb5c7/pure-D/README.md) · [F 首轮终端表格](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70c512.txt)

### F 组复测结果

**同一热服务复测**得到 [18,166.85 tok/s，Mean TPOT 19.116 ms](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70repeat.png)。两轮合计 6144 条，按总输出除以两个窗口的总时长，整机 **18,210.19 tok/s**，比同并发 B 组高 **1.70%**。相比之前 B 组 768 并发，吞吐高 0.77%，首 token 平均少等 10.98 秒。B 只有一轮，F 两轮之间没有重启，尚不能认定这点增益能跨环境复现。

**选 F 的前提是按平均 TPOT 验收。** 两轮分别有 1587 和 1534 条请求的 TPOT ≥ 20 ms，合计占 50.8%。首轮的中位 TPOT 为 20.16 ms，复测为 19.99 ms。若要求大多数请求低于 20 ms，这两轮合起来不满足。

[8 卡 profiling 与 CPU 序列长度镜像对照](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7672848343)显示，打开镜像后同步等待前移，正式吞吐降至 17,700.27 tok/s。F 组继续保留 `SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0`。

![F 组 512 并发原始终端截图](https://raw.githubusercontent.com/AkiYangDev/sglang/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70c512.png)

</details>

<details>
<summary>可选 H 组 · 仅复测 #1574 时阅读，精度仍待验证</summary>

### 从旧版 F 构建 H · 已使用开头固定提交的读者可跳过

**本文 F 组的命令和结果均不依赖 #1574。** 从旧提交 `c5b9a8f3` 构建 H 时，需加上 [PR #1574](https://github.com/Ascend/sglang/pull/1574) 的改动。下方 H 包包含补丁，复现历史结果时客户端请用上方固定 ID 包。启动脚本和客户端正式命令沿用 F 组，服务端 `SGLANG_PATH` 指向打过补丁的独立源码目录。

H 在验证图回放时直接复用设备端的序列长度，减少主机等待。两组各 6144 条，失败 0。H 的整机输出吞吐提高 **14.74%**，TPOT ≥ 20 ms 的请求由 3121 条降为 46 条。**H 仍待精度验证。** 固定路由的 8 条短输出探针中，有 3 条未在两组间复现相同输出。

[下载 H 复测包](https://raw.githubusercontent.com/AkiYangDev/sglang/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/pure-D-H.zip) · [复测步骤](https://github.com/AkiYangDev/sglang/blob/f55dea71e1c3c4fd4afbafe39d918e64cafc21ba/README.md) · [两轮终端截图、原始表格、profiling 和输出差异](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7673610516)

</details>

<details>
<summary>调优记录 · 固定 512 并发的 B、C、D、E、F 对照</summary>

### 固定 512 并发，哪些改动有用？

每个正式窗口 3072 条，失败 0。客户端峰值 512，服务端上限 448。全部使用同一份合成 token ID，输入 131072、输出 1024。请求命中率 100%，每条命中 130944 个 token。只按 **Mean TPOT < 20 ms** 验收，按整机输出速度比较。点组名打开完整启动脚本。

| 方案 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡 (tok/s/卡) | 相对 B | 记录 |
|---|---:|---:|---:|---:|---:|---:|---|
| **[F · 贪心 4 个，间隔 70](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/serve-F.sh)** | 6,052.53 | 19.199 | 25,693.55 | 18,253.74 | 2,281.72 | +1.94% | [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70c512.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70c512.txt) |
| [F 复测 · 贪心 4 个，间隔 70](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/serve-F.sh) | 5,988.06 | 19.116 | 25,543.58 | 18,166.85 | 2,270.86 | +1.45% | [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70repeat.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/int70repeat.txt) |
| [B · 4 个候选](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/serve-B.sh) | 6,504.97 | 19.245 | 26,192.83 | 17,906.67 | 2,238.33 | 基准 | [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/mid512.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/mid512.txt) |
| [C · 3 个候选](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/serve-C.sh) | 6,613.30 | 19.557 | 26,620.08 | 17,391.79 | 2,173.97 | -2.88% | [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/gamma3c512.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/gamma3c512.txt) |
| [D · 贪心 4 个](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/serve-D.sh) | 6,460.58 | 19.113 | 26,013.09 | 18,042.72 | 2,255.34 | +0.76% | [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/greedy512.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/greedy512.txt) |
| [E · 贪心 5 个](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/serve-E.sh) | 6,808.81 | 20.762 | 28,048.58 | 16,561.88 | 2,070.24 | -7.51% | [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/gamma5c512.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/gamma5c512.txt) |

**如何读这组对照**

- **C 对 B，少提一个候选。** 严格接受率从 83.26% 升到 97.21%，但每轮可接受的候选更少，总验证轮数增加 10.57%，吞吐下降 2.88%。只看接受率会选错方案。
- **D 对 B，只开贪心草稿。** `SGLANG_DSPARK_USE_GREEDY_DRAFT=1` 让草稿选概率最大的候选，[不保留逐步 logits](https://github.com/Ascend/sglang/blob/c5b9a8f3641f29042ac182c0427de5c7bbc9279f/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L269-L303)。日志确认贪心草稿进入了图。单轮输出高 0.76%，但单条 TPOT ≥ 20 ms 的请求多了 154 条，不能据此认定有稳定收益。只测了温度 0，未验证业务精度。
- **E 对 D，多提一个候选。** 平均接受长度 AL 升到 4.728，验证轮数减少 5.95%，整机输出却下降 8.21%。平均 TPOT 为 **20.762 ms，未通过**。候选数改变时，验证宽度按候选数加一设置，每卡分发容量随之调整。B、C、D、E 分别为 288、224、288、336。
- **F 对 D，只改调度间隔。** D 的 3072 条里有 985 条恰好验证 207 轮，另有 1592 条验证 261～265 轮。若每 64 轮补入一次新请求，207 轮结束的请求可能要等到 256 轮才有新请求补位。改成 70，最近的补位机会可能是 210 轮。这是选参依据，实际调度还受小批次和跨卡同步影响，详见[调度器实现](https://github.com/Ascend/sglang/blob/c5b9a8f3641f29042ac182c0427de5c7bbc9279f/python/sglang/srt/managers/scheduler.py#L1521-L1566)。

F 的两轮全程平均分别有 350.1 和 346.9 条请求处于首 token 至末 token 之间，D 为 344.5 条。这里用所有请求的生成时长之和除以整个测试窗口，反映客户端能观察到的生成重叠程度，不能当作 NPU 实际批量。

| 方案 | AL | 严格接受率 | 接受 / 提议 | 验证轮数 | 正式窗口 (s) | TPOT ≥ 20 ms 条数 |
|---|---:|---:|---:|---:|---:|---:|
| F | 4.311 | 81.55% | 2,410,866 / 2,956,336 | 739,084 | 172.333 | 1,587 |
| F 复测 | 4.305 | 81.39% | 2,409,704 / 2,960,748 | 740,187 | 173.158 | 1,534 |
| B | 4.382 | 83.26% | 2,422,393 / 2,909,556 | 727,389 | 175.674 | 1,305 |
| C | 3.913 | 97.21% | 2,345,516 / 2,412,858 | 804,286 | 180.874 | 952 |
| D | 4.333 | 82.06% | 2,414,320 / 2,942,208 | 735,552 | 174.349 | 1,459 |
| E | 4.728 | 71.07% | 2,458,340 / 3,459,100 | 691,820 | 189.938 | 1,707 |

<details>
<summary>展开查看历史命令、预热记录和计数口径</summary>

[历史命令和原始计数](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json)按执行顺序归档。B 沿用上一批 512 并发结果，F 两轮之间没有重启服务，也没有重新预热。

服务启动后先逐卡预热前缀，再单跑 448 条请求。首次编译可能影响预热表现，下面几轮都排除在正式测试之外。

- C 组预热，Mean TPOT 28.826 ms，[命令和计数](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json) · [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeC448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeC448.txt)
- D 组预热，Mean TPOT 16.198 ms，[命令和计数](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json) · [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeD448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeD448.txt)
- E 组预热，Mean TPOT 34.166 ms，[命令和计数](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json) · [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeE448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeE448.txt)
- F 组预热，Mean TPOT 16.330 ms，[命令和计数](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json) · [截图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeF448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/primeF448.txt)

正式截图直接截自 SSH 终端。预热截图由终端回显原始结果表后截取。终端只显示一位小数，表格保留逐请求时间戳复算的精度。AL 是每条请求返回的平均接受长度再取均值。严格接受率用所有请求的接受数之和除以提议数之和，每条都核对了提议数等于验证轮数乘以候选数。未单独测量草稿和验证算子的设备耗时。

[运行参数与截图目录](https://github.com/AkiYangDev/sglang/tree/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512) · [逐请求 CSV](https://raw.githubusercontent.com/AkiYangDev/sglang/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/requests.zip) · [命令、指标和接受数直方图](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json)

</details>

</details>

<details>
<summary>历史归档 · 其他并发、旧复测包、测量口径</summary>

## 1. 前期对照 · A、B 两组的六轮正式结果

各轮 3072 条，共 18,432 条，实际峰值均达到表中并发，失败数均为 0。只按 **Mean TPOT < 20 ms** 验收。点击每行末尾可看原始终端表格。

| 配置 / 并发 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) | 验收 | 原始记录 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B / 512 | 6,504.97 | **19.245** | 26,192.83 | 17,906.67 | 2,238.33 | 通过 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/mid512.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/mid512.txt) |
| B / 768 | 17,001.49 | **19.110** | 36,550.64 | 18,071.54 | 2,258.94 | 通过 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/full768.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/full768.txt) |
| B / 448 | 3,891.65 | **19.250** | 23,584.43 | 17,482.17 | 2,185.27 | 通过 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/tune448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/tune448.txt) |
| A / 384 | 2,411.27 | **18.530** | 21,367.67 | 17,148.14 | 2,143.52 | 通过 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/test384.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/test384.txt) |
| A / 320 | 2,387.41 | **17.595** | 20,387.56 | 14,989.17 | 1,873.65 | 通过 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/base320.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/base320.txt) |
| A / 448 | 2,663.28 | **21.302** | 24,455.43 | 17,285.33 | 2,160.67 | 超标 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/main448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/main448.txt) |

- **前期六轮的最高值相对哪个基线提升了多少？** 从 A 组 320 并发到 B 组 768 并发，整机输出提升 **20.56%**。这个数字包含服务配置和客户端并发两方面的变化。只看同为 448 并发的两轮，输出提升 **1.14%**，主要收益是平均 TPOT 进入 20 ms 以内。
- **为什么不直接推荐最高并发？** B 组 768 并发比 512 并发只多出 164.88 tok/s，平均首 token 却多等约 10.50 秒。服务端同时在跑的请求仍有上限。若首 token 更重要，A 组 384 并发也值得考虑。
- **均值过线不代表每条过线。** B 组 768 并发的 3072 条请求中有 1321 条 TPOT ≥ 20 ms，P99 为 23.4 ms。每个配置点只有一次正式窗口，512 和 768 之间的小幅差距还不能证明稳定优势。

<details>
<summary>展开查看 768 并发终端截图、各轮统计窗口和投机计数</summary>

![B 组并发 768，3072 条全部成功，输出吞吐 18071.5415 token/s](https://raw.githubusercontent.com/AkiYangDev/sglang/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/full768.png)

| 组别 / 并发 | 窗口 (s) | 平均接受长度 AL | 严格接受率 | 接受 / 提议 | 验证轮数 | TPOT ≥ 20 ms 的请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B / 512 | 175.674 | 4.382 | 83.26% | 2,422,393 / 2,909,556 | 727,389 | 1305 |
| B / 768 | 174.071 | 4.372 | 83.02% | 2,420,835 / 2,915,984 | 728,996 | 1321 |
| B / 448 | 179.939 | 4.365 | 82.81% | 2,419,378 / 2,921,644 | 730,411 | 1345 |
| A / 384 | 183.444 | 4.373 | 83.04% | 2,420,953 / 2,915,332 | 728,833 | 1316 |
| A / 320 | 209.867 | 4.352 | 82.53% | 2,417,467 / 2,929,364 | 732,341 | 266 |
| A / 448 | 181.988 | 4.331 | 82.01% | 2,413,956 / 2,943,532 | 735,883 | 1836 |

AL 取每条响应的 `spec_accept_length` 再求均值。严格接受率取全部 `spec_num_correct_drafts` 之和除以 `spec_num_proposed_drafts` 之和，逐条校验提议数等于 4 倍验证轮数以及命中直方图。单独的草稿与验证算子耗时未采集。

终端表格将毫秒值显示到一位小数。上表用原始流式事件重新计算，每条 TPOT 为（末 token 时间 − 首 token 时间）/ 1023。已核对 AISBench 原始表、服务端计数增量和每条请求的缓存记录。[逐请求 CSV](https://raw.githubusercontent.com/AkiYangDev/sglang/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/requests.zip) 中的 start / end 为客户端同一时钟的秒数。

</details>

## 2. 测试条件

单机 8 卡 Ascend NPU，CANN 9.2.0，PyTorch / torch_npu 2.13.0，AISBench 3.1.0。[Ascend/sglang · release/20261215 · c5b9a8f3](https://github.com/Ascend/sglang/commit/c5b9a8f3641f29042ac182c0427de5c7bbc9279f)，运行目录的 Python 源码树与该提交一致。TP8、Attention DP8、EP8。

- **不使用静态专家布局**。每轮从 `/server_info` 核对 `init_expert_location=trivial`、`ep_dispatch_algorithm=None`、`enable_eplb=False`、`ep_num_redundant_experts=0`。不加载专家布局文件，也没有动态重排或冗余专家。
- **纯 D** 用同一条固定的合成 token ID 序列预热每个 DP rank。正式轮每次 3072 个流式请求，每条输入 131072、输出 1024。所有请求都复用缓存，每条实际复用 130944 个 token（99.9023%）。匹配保留至少一个输入位置，再按每页 128 个 token 向下对齐，所以还有 128 个 token 要算。
- **压测** 用带固定 ID 适配器的 AISBench CLI 和默认性能计算器。请求适配器发送固定 token ID 并保留缓存与投机统计。`temperature=0`、`ignore_eos=True`、`request_rate=0`（不限速）。结果适用于这条热前缀，不能直接推到多前缀或真实业务。
- **验收** 先要求零失败、长度和缓存逐条符合预期，再要求 Mean TPOT 严格小于 20 ms，达标点按整机输出吞吐比较。整机吞吐用 3,145,728 个输出 token 除以从首条请求发出到末条结束的时间，包含排队、首 token 和尾部排空。单卡值除以 8。

## 3. A 和 B 的启动参数有什么区别

两组都使用目标分支的原始代码。主模型 `prefill=alltoallv`、`decode=fused_op`，草稿模型显式覆盖 `decode=low_latency`，避免草稿继承主模型的融合配置。DSPARK 每轮提议 4 个候选，主模型验证宽度 5。Prefill 图关闭，Decode 图开启。背景见 [MegaMoE 配置说明 #11](https://github.com/AkiYangDev/sglang/issues/11)。

| 参数 | [A 组启动脚本](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/pure-D/serve-A.sh) | [B 组启动脚本](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/pure-D/serve-B.sh) | 作用 |
|---|---|---|---|
| `--load-balance-method` | `round_robin` | `total_requests` | A 轮流分发，B 按各 DP rank 的请求负载分发。只改变请求去向，专家留在原卡上 |
| `--max-running-requests` | 768 | 448 | 限制同时运行的请求数。客户端并发可高于此值，多出的请求需要等候 |
| 最大 Decode 图档 / 每卡分发容量 | 96 / 480 | 56 / 288 | B 的最大图需要 56 × 5 = 280 行，288 行可以覆盖。中间图档也相应调整 |
| `--prefill-decode-interval` | 40 | 64 | 每次处理新输入后，给生成中的请求留出更多连续 Decode 轮次。两组最小批量阈值均为 2 |
| `SGLANG_OPT_FUSE_WQA_WKV` | 0 | 1 | B 打开合并投影开关 |

两组都保留 `SGLANG_RAGGED_VERIFY_MODE=static`，它控制 DSPARK 的验证方式。`--mem-fraction-static` 是静态内存预算比例。二者都不指定专家布局。可对照 [A 组运行参数](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/A.json) 和 [B 组运行参数](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/B.json)。

**同并发的对照更能说明问题。** 448 并发下，B 组相对 A 组的 Mean TPOT 从 21.302 降至 19.250 ms，平均 TTFT 从 2.66 增至 3.89 s，整机输出从 17,285.33 增至 17,482.17 tok/s（+1.14%）。这次同时调整了多项参数，无法把变化单独归因到其中一项。

## 4. 复测包和历史命令

[旧版归档包](https://raw.githubusercontent.com/AkiYangDev/sglang/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D-aisbench.zip) · [环境和完整步骤](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D/README.md) · [本次逐请求 CSV](https://raw.githubusercontent.com/AkiYangDev/sglang/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/requests.zip) · [本次指标](https://github.com/AkiYangDev/sglang/blob/47e69986375a0b66512b9fadcaf2c6d6407177c2/fixed-512/metrics.json) · [前期六轮命令和计数](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/metrics.json)

复现 F 组历史结果请按固定 ID 包的 README 执行。下方折叠区仅存档前期 A、B 组命令。

<details>
<summary>前期六条正式命令、预热轮和异常说明</summary>

按实际运行顺序列出。A 组、B 组分别启动，组内复用已预热服务。A、B 的 448 条预热使用单独的数据索引。旧版复测包为这一步提供 `warm448.py`，正式配置始终用 3072 条。

[查看前期六轮的实际命令和计数](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/metrics.json)。

| 不计入正式排名的轮次 | 请求数 | 平均 TPOT (ms) | 记录 |
|---|---:|---:|---|
| A 客户端联调 | 8 | 7.654 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/mini.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/mini.txt) |
| A 高并发预热 | 448 | 32.208 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/heat448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/heat448.txt) |
| B 高并发预热 | 448 | 16.608 | [截图](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/primeB448.png) · [原文](https://github.com/AkiYangDev/sglang/blob/6dea9aacbb7a1fd37a211fed56a065b3128c35fb/results/primeB448.txt) |

- 首次联调遇到客户端动态链接器报错。限制客户端线程并预加载系统 libgomp 后通过。移植时还遇到 AISBench 数据路径解析和宿主机路径不可见的问题。这些失败均在请求发出前发生，未计入服务端性能结果。
- 复测包在客户端容器内生成绝对路径。另换目录验证过生成的输入 ID、样本索引、配置与实测一致（路径按目录变化）。512 和 768 两轮截图直接截取执行命令的 SSH 终端。其他截图在终端回显已保存的命令和原始结果表后截取。公开版保留原始指标表，完整调试日志留在测试机。
- 以上为同机测试，尚未在第二台机器复核。两个启动脚本已将机器相关路径参数化，移植版启动命令做过语法和参数核对，未在其他环境重新加载权重。

</details>

</details>

</details>