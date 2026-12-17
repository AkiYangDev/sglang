## 128K / 1，前缀命中 0% · 16 路上下文并行，按连续位置计算索引

**不限速时单卡输入 5207.80 tok/s，平均 TTFT 11.42 秒。** 相同的 16 条输入，上一轮单卡 5017.59 tok/s，本轮增加 3.79%。按不限速实测 QPS 向下截到每秒 0.3 条后，单卡 4818.39 tok/s，平均 TTFT 4.89 秒。单卡超过 10000 tok/s 的目标仍未达到。

Ascend 910C 单机 8 卡、16 个逻辑设备，CANN 9.2 B069.post2，DeepSeek-V4.1-Flash-1017 W4A8。服务基于 [release/20261215 · c1df3cd9](https://github.com/Ascend/sglang/commit/c1df3cd971884b503d65d8b6117f88210075ec04)，含 #1599。沿用前一轮的 Page8 算子、CP 优化与在线专家均衡，未使用静态专家布局。

| 并发 / 请求 | 设定请求/秒 | 实测 QPS | Mean TTFT (ms) | Mean E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 16 | 0 | 0.3179 | 11417.9 | 11418.3 | 41662.43 | **5207.80** |
| 2 / 8 | 0 | 0.3170 | 5924.1 | 5924.6 | 41549.74 | **5193.72** |
| 4 / 16 | 0.3 | 0.2941 | 4890.8 | 4891.2 | 38547.13 | **4818.39** |

三轮均为原生 AISBench 全程统计，0 失败。服务端每条新算 65536 + 65536 token，缓存命中 0。输出只有 1 个 token，无 TPOT。整机输入吞吐取 Input Token Throughput，除以 8 得单卡值。

[完整启动脚本](gc.sh) · [索引改动](cp-group.patch) · [跨卡交换实现](groupcp.py)

### 并发 4，16 条请求，不限速

[原始终端输出](gc4/terminal.log) · [AISBench CSV](gc4/gc4.stats.csv) · [时间戳](gc4/gc4.rows.csv) · [分块记录](gc4/prefill.csv)

![gc4 AISBench 终端截图](gc4/terminal.png)

### 复测

**终端一**。在解压目录运行。实验组需要另备兼容的 Page8 算子、同分回退和 CP 适配，公开包未分发这些依赖。将带 Page8 适配的源码副本放在 `grouped/python`，算子环境由 `p8trial/env.sh` 加载，`groupcp.py` 放在解压目录。三个补丁作用于该副本。仅有原版环境时可按下文的原版流程单独测基线。

```bash
set -eo pipefail
export MODEL_PATH=/weights SGLANG_PATH=/sglang
for patch in cp-online.patch cp-attn.patch cp-group.patch; do
    patch --dry-run -d grouped -p1 < "$patch"
    patch -d grouped -p1 < "$patch"
done
bash gc.sh
```

<details>
<summary>完整服务启动命令</summary>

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
export PYTHONPATH=$PWD/grouped/python:$PWD:$PYTHONPATH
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

**终端二**。服务就绪后，在同一目录运行。GSM8K 题目重复扩展至指定长度，预热用第 65 题，并发 2 用前 8 题，并发 4 用第 9 至 24 题。只预热一次，限速轮沿用同一服务。换机复测时最后一行的请求速率按当地并发 4 不限速结果向下截到一位小数。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
python3 prepare_c2.py
python3 prepare_c4.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir gc2
ais_bench c4.py --mode perf --batch-size 4 --request-rate 0 --num-warmups 0 --debug --work-dir gc4
ais_bench c4.py --mode perf --batch-size 4 --request-rate 0.3 --num-warmups 0 --debug --work-dir gcrr
```

### 收益怎么验证

CP16 原本按位置交错切分，第 0 路拿到位置 0、16、32 等。对未压缩的候选索引层，先交换查询与权重，把 16 个连续位置放在一起计算，再将结果送回原路。压缩比 2 的索引仍走原实现。表中计入了两次方向的跨卡交换。

独立预热时在线重排耗时 1.714 秒。16 个 rank、两个分块共 32 次索引和候选块比对均无差异。正式三轮首 token 分别与对应输入的 MegaMoE 基线一致，仅验证单 token 输出。

<details>
<summary>限速轮与并发 2 的终端截图</summary>

#### 并发 4，0.3 请求/秒

[原始终端输出](gcrr/terminal.log) · [AISBench CSV](gcrr/gcrr.stats.csv) · [时间戳](gcrr/gcrr.rows.csv) · [分块记录](gcrr/prefill.csv)

![gcrr AISBench 终端截图](gcrr/terminal.png)

#### 并发 2，不限速

[原始终端输出](gc2/terminal.log) · [AISBench CSV](gc2/gc2.stats.csv) · [时间戳](gc2/gc2.rows.csv) · [分块记录](gc2/prefill.csv)

![gc2 AISBench 终端截图](gc2/terminal.png)

</details>
