## 128K 纯 Prefill · 在线专家均衡与 CP 优化

**单卡输入 5017.59 tok/s，平均 TTFT 11.85 秒。** 并发 4 发送 16 条请求，使用与上一版相同的独立样本，单卡从 4058.61 提升到 5017.59 tok/s，增幅 23.6%。按测得的 0.3062 QPS 降到每秒 0.3 条请求后，实测单卡 4052.57 tok/s，平均 TTFT 7.55 秒。时延满足 20 秒要求，单卡仍未超过 10000 tok/s。

单机 8 张 Ascend 910C，16 个逻辑设备，CANN 9.2 B069.post2，DeepSeek-V4.1-Flash-1017 W4A8。基于 [release/20261215 · c1df3cd9](https://github.com/Ascend/sglang/commit/c1df3cd971884b503d65d8b6117f88210075ec04)，已包含 #1599。**本节是额外装有 Page8 算子并修改过服务端代码的实验结果**。没有指定静态专家布局。

[完整启动脚本](bcfast.sh) · [提前均衡实验补丁](cp-online.patch) · [CP 实验补丁](cp-attn.patch)

| 配置 | 并发 / 请求 | 设定请求/秒 | 实测 QPS | Mean TTFT (ms) | Mean E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 独立样本 · 不限速 | 4 / 16 | 0 | 0.3062 | 11852.0 | 11852.4 | 40140.74 | **5017.59** |
| 独立样本 · 限速 | 4 / 16 | 0.3 | 0.2473 | 7548.6 | 7548.9 | 32420.59 | **4052.57** |
| 提前均衡 + CP 优化 | 2 / 8 | 0 | 0.3050 | 6156.9 | 6157.3 | 39982.07 | **4997.76** |
| 提前均衡和配套开关 | 2 / 8 | 0 | 0.2929 | 6411.4 | 6411.7 | 38388.64 | **4798.58** |
| 每 8 步重排 | 2 / 8 | 0 | 0.2561 | 7390.4 | 7390.7 | 33573.58 | **4196.70** |

限速轮的[逐请求时间戳](bfrr/bfrr.rows.csv)显示，两段没有在途请求的时间合计 11.98 秒，计入 64.69 秒全程。设定速率与实测完成速率因此要分开看。

全部请求成功，0 失败。每条输入 131072，输出 1，TPOT 无相邻 token 可测。按 AISBench 全程 Input Token Throughput 除以 8。服务端每条计算两个 65536 token 块，前缀缓存关闭，命中 0。所有轮次的请求数均为并发的 4 倍。

**独立样本 · 不限速，并发 4**　[终端输出](bf4/terminal.log) · [AISBench CSV](bf4/bf4.stats.csv) · [请求时间戳](bf4/bf4.rows.csv) · [分块和命中](bf4/prefill.csv)

![bf4 的 AISBench 终端截图](bf4/terminal.png)

### 复测步骤

在装有原生 AISBench 的环境中解压压测包。以下两个终端进入同一目录。输入沿用 GSM8K 单题重复扩展的合成长文本，前 8 题供并发 2 使用，第 9 至 24 题供并发 4 使用，另取第 65 题预热。该数据适合对比同一批输入的配置变化，不能直接推断业务语料的吞吐。

**终端一，启动服务**。将权重和代码路径换成本机实际路径。实验环境另需兼容的 `aclnnLightningIndexerV2Page8`、同分回退和 CP 适配。启动脚本从 `p8trial/env.sh` 加载算子，`bcf/python` 是基于上述提交、包含 Page8 适配及两个补丁的源码副本。公开包未分发额外的 Page8 依赖。只有标准环境时可用下文的原版服务，结果应单独记录。

```bash
export MODEL_PATH=/weights SGLANG_PATH=/sglang
bash bcfast.sh
```

<details>
<summary>展开全部启动参数</summary>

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

source p8trial/env.sh
export PYTHONPATH=$PWD/bcf/python:$PWD:$PYTHONPATH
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
export SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY=1
export SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE=128
export SGLANG_OPT_DSV41_A3_EPLB_BOOTSTRAP=1
export SGLANG_OPT_DSV41_A3_EPLB_SHARD=1
export SGLANG_OPT_DSV41_A3_PACKED_GATE=1
export SGLANG_OPT_DSV41_A3_GATE_DRAW_OVERLAP=1
export SGLANG_OPT_DSV41_A3_MHC_Q_OVERLAP=1
export SGLANG_OPT_DSV41_A3_MHC_GATE_OVERLAP=1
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
 --enable-metrics --enable-cache-report --disable-decode-cuda-graph --disable-prefill-cuda-graph --enable-eplb --ep-num-redundant-experts 64 --ep-dispatch-algorithm dynamic --eplb-rebalance-num-iterations 128 --expert-distribution-recorder-buffer-size 64
```

</details>

**终端二，服务就绪后按顺序执行**。最后一行的 0.3 取自上一次不限速的实测 QPS，换机时按当地结果向下截到一位小数。重复执行请换一个空的工作目录。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
python3 prepare_c2.py
python3 prepare_c4.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir bf2
ais_bench c4.py --mode perf --batch-size 4 --request-rate 0 --num-warmups 0 --debug --work-dir bf4
ais_bench c4.py --mode perf --batch-size 4 --request-rate 0.3 --num-warmups 0 --debug --work-dir bfrr
```

### 时间省在哪里

- [每 8 步重排](cbal.sh)时，8 条请求的测试窗口内发生两次专家迁移，合计 2.953 秒。采样时 SglMegaMoe 的设备耗时从 [较早的 1834 ms](mp.txt) 降到 [1065 ms](cb.txt)。这是不同配置下的单请求采样，包含其他改动，不用于计算表中吞吐。
- [提前均衡](bc.sh)用各卡汇总的真实路由计数过滤小请求，首次规划提前，常规周期拉长到 128 步，同时打开分片规划和门控等开关。首轮重排在单独的预热请求中完成，耗时 1.727 秒，叠加 CP 优化后为 1.734 秒。表中均为预热后的全程结果，短任务要另计这笔开销。
- CP 按查询构造注意力元数据，省去切分前未使用的一份。无效行沿用设备端逐行清零逻辑，避免每层整块改写输出。8 条同输入单卡从 4798.58 增至 4997.76 tok/s。
- 预热时各轮都做了 16 个 rank × 8 次 Page8 索引比对，结果一致。正式请求与此前同输入的 MegaMoE 对照逐条比较首 token，并发 2 时 8/8 一致，并发 4 两轮各 16/16 一致。这个检查只覆盖首 token。

<details>
<summary>限速复测与并发 2 逐轮截图</summary>

**独立样本 · 限速，并发 4**　[终端输出](bfrr/terminal.log) · [AISBench CSV](bfrr/bfrr.stats.csv) · [请求时间戳](bfrr/bfrr.rows.csv) · [分块和命中](bfrr/prefill.csv)

![bfrr 的 AISBench 终端截图](bfrr/terminal.png)

**提前均衡 + CP 优化，并发 2**　[终端输出](bf2/terminal.log) · [AISBench CSV](bf2/bf2.stats.csv) · [请求时间戳](bf2/bf2.rows.csv) · [分块和命中](bf2/prefill.csv)

![bf2 的 AISBench 终端截图](bf2/terminal.png)

**提前均衡和配套开关，并发 2**　[终端输出](bc2/terminal.log) · [AISBench CSV](bc2/bc2.stats.csv) · [请求时间戳](bc2/bc2.rows.csv) · [分块和命中](bc2/prefill.csv)

![bc2 的 AISBench 终端截图](bc2/terminal.png)

**每 8 步重排，并发 2**　[终端输出](cb2/terminal.log) · [AISBench CSV](cb2/cb2.stats.csv) · [请求时间戳](cb2/cb2.rows.csv) · [分块和命中](cb2/prefill.csv)

![cb2 的 AISBench 终端截图](cb2/terminal.png)


</details>
