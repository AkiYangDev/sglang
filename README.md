## 推荐配置｜128K 纯 Prefill，零命中，并发 12，48 条请求

**单卡输入 11074.81 tok/s，平均 TTFT 17.74 秒，最大 17.94 秒。** 同一服务换 48 条未参与预热和调参的输入复测，单卡 11085.73 tok/s，平均 TTFT 17.72 秒。两轮均满足平均 TTFT 低于 20 秒、每张物理卡输入吞吐超过 10000 tok/s 的要求。

[完整启动脚本](start.sh) · [测试时的 SGLang 源码](https://github.com/Ascend/sglang/tree/1633629bb62eef364074aee22327bdd0563d9b0b)

| 输入集 | 成功/总数 | QPS | 平均 TTFT (ms) | P90 TTFT (ms) | 最大 TTFT (ms) | 平均 E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 主测 | 48/48 | 0.6760 | 17736.2 | 17914.6 | 17937.9 | 17736.7 | 88598.47 | **11074.81** |
| 独立复测 | 48/48 | 0.6766 | 17718.7 | 17801.1 | 17849.9 | 17718.9 | 88685.81 | **11085.73** |

- **实测环境**　单机 8 张 Ascend 910C，16 个逻辑设备。CANN 9.2 B069.post2、sgl-kernel-npu 2026.11.0.post4、AISBench 3.1.0，模型 DeepSeek-V4.1-Flash-1017 W4A8。
- **代码和并行配置**　使用 Ascend/sglang 的 `release/20261215` 原版 `1633629bb62eef364074aee22327bdd0563d9b0b`，包含 #1599、#1600。核对了 `python/` 下 7182 个文件，均与该提交一致。没有额外补丁或 Page8 算子。TP16、Attention DP16、EP16，未开 CP。MegaMoE 配合动态 EPLB，没有静态专家布局。
- **统计范围**　两轮均为同一服务完成首次专家重排后的全程测试，`request-rate=0` 表示不限速，客户端最多同时发 12 条。每轮 48 条，0 失败。每条实际输入 131072、输出 1，TPOT 无可测间隔。每轮 384 个分块，每块 16384 个新 token，缓存命中 0。单卡取终端下方的 **Input Token Throughput ÷ 8**。
- **复测前提**　主测使用 GSM8K 第 1～48 题，独立复测使用第 385～432 题，各自重复题面扩展到指定长度。主测题此前用于并发 16 测试。两轮输入哈希无交集。主测和复测均未重启服务，冷启动和限速结果另列在后面。

### 1. 启动服务，所有参数放在同一个终端执行

在已有 CANN 9.2、ATB、SGLang 运行依赖和对应模型权重的容器里执行。将 `MODEL_PATH` 和 `SGLANG_PATH` 换成本机目录。`SGLANG_PATH` 指向上述提交的仓库根目录，`MODEL_PATH` 指向模型权重目录。可以直接执行下方整段，或设置这两个路径后运行 `bash start.sh`。保留终端一，看到 `The server is fired up and ready to roll!` 后在同一容器打开终端二。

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

### 2. 生成输入，运行原生 AISBench

在终端二进入解压后的复测包目录，使用已安装原生 `ais_bench` 的环境。先执行一次下面的准备命令。`prepare.py` 只生成输入文件和原生配置，预热和压测都通过 AISBench 发请求。请在两个终端设置相同的模型路径。工作目录名可按需修改。

```bash
set -eo pipefail
export MODEL_PATH=/weights
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
curl -fsS http://127.0.0.1:30128/health
python3 prepare.py
```

**并发 12，48 条主测。** 已完成在线均衡的服务可直接运行。刚启动的服务请先看下方的预热记录。

```bash
ais_bench c12.py --mode perf --batch-size 12 --request-rate 0 --num-warmups 0 --debug --work-dir c12dp
```

**并发 12，另取 48 条复测。** 同一服务、同一配置，只换输入文件和输出目录。

```bash
ais_bench fresh12.py --mode perf --batch-size 12 --request-rate 0 --num-warmups 0 --debug --work-dir confirm12
```

### 3. 原始终端截图

#### 主测 · 11074.81 tok/s/卡

[原始终端输出](c12dp/terminal.log) · [AISBench CSV](c12dp/c12dp.stats.csv) · [逐请求时间戳](c12dp/c12dp.rows.csv) · [服务端分块和缓存记录](c12dp/c12dp.chunks.csv)

![c12dp 原生 AISBench 终端截图](c12dp/terminal.png)

#### 独立复测 · 11085.73 tok/s/卡

[原始终端输出](confirm12/terminal.log) · [AISBench CSV](confirm12/confirm12.stats.csv) · [逐请求时间戳](confirm12/confirm12.rows.csv) · [服务端分块和缓存记录](confirm12/confirm12.chunks.csv)

![confirm12 原生 AISBench 终端截图](confirm12/terminal.png)

### 4. 冷启动、预热和限速的区别

参考 [同事的 16K / 64K 零命中测试](https://github.com/vstone-w/sglang/issues/43#issuecomment-7796005260)，保留 DP16、MegaMoE、在线均衡和两项 SWA 有界回放。128K 版本将上下文设为 139264、总 token 容量设为 163840。启动时填入的 262144 会被 DP16 均分，每路实际 16384，所以每条 128K 请求分 8 块。

本次先用 192 条 64K 输入预热，不计入任何 128K 结果。预热结束时尚未完成首次在线重排。它发生在并发 16 的第一轮 128K 请求中，服务端记录重排耗时 2.523 秒。首轮平均 TTFT 21.07 秒。按首轮 0.7585 QPS 向下截至 0.7 后，实测 TTFT 更高。**上方达标数据只对应并发 12 不限速，不能用于说明限速流量或冷启动也能达标。**

<details>
<summary>从冷启动重放前序负载，查看并发 16 的完整结果</summary>

如需重放本次服务在主测前经历的负载，在新服务就绪后，先在终端二设置好模型路径和线程环境变量，用以下命令生成全部输入并依次运行。之后执行上方的两条并发 12 命令。192 条 64K 预热是本次实验记录，其他环境首次均衡的时机要看服务日志中的 `A3 online EPLB planned` 和 `rebalance end`。

```bash
python3 prepare.py --history
ais_bench pre43.py --batch-size 16 --request-rate 0 --mode perf --num-warmups 0 --debug --work-dir orig43-warm
ais_bench p128.py --mode perf --batch-size 16 --request-rate 0 --num-warmups 0 --debug --work-dir orig43
ais_bench p128.py --mode perf --batch-size 16 --request-rate 0.7 --num-warmups 0 --debug --work-dir rate43
ais_bench p128.py --mode perf --batch-size 16 --request-rate 0 --num-warmups 0 --debug --work-dir hot43
ais_bench fresh43.py --mode perf --batch-size 16 --request-rate 0 --num-warmups 0 --debug --work-dir hold43
```

| 输入集 | 成功/总数 | QPS | 平均 TTFT (ms) | P90 TTFT (ms) | 最大 TTFT (ms) | 平均 E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [首次不限速](orig43/terminal.png) | 64/64 | 0.7585 | 21071.3 | 27989.6 | 28046.9 | 21071.6 | 99420.98 | **12427.62** |
| [限速 0.7](rate43/terminal.png) | 64/64 | 0.2662 | 54199.2 | 63813.5 | 66538.7 | 54199.7 | 34891.98 | **4361.50** |
| [重排后不限速](hot43/terminal.png) | 64/64 | 0.8522 | 18754.7 | 18973.9 | 19035.9 | 18755.3 | 111693.72 | **13961.71** |
| [重排后独立输入](hold43/terminal.png) | 64/64 | 0.8522 | 18753.2 | 18786.9 | 18838.2 | 18753.5 | 111695.25 | **13961.91** |

主测的 48 条首 token 与同一 DP16 服务并发 16 的重叠样本全部一致，与早期不同代码及算子配置的 CP16 对照有 45/48 和 46/48 一致。第二轮使用了新输入，无逐条对照。单 token 测试无法验证完整生成精度。

</details>
