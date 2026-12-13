## 推荐配置与结论

**两轮都达到目标。** P→D 用 Mooncake Transfer Engine，P 端 HiCache L3 用 Mooncake Store，并在每轮正式请求前确认 Store 的内存占用已归零、SSD 对象仍在。两端均为 [Ascend/sglang release/20261215 · 176f884](https://github.com/Ascend/sglang/tree/176f8847eb0f25a8f8c2e25c5c98e218778797f9) 的原始源码，**不需要另打补丁**。环境为 CANN 9.2，双机各 8 卡，1P1D，开启 DSPARK。以下是同一对热服务上的两次独立清缓存复测。

| 原生 AISBench 3.1.0 | 第一轮 mcf1 | 第二轮 mcf2 |
| --- | ---: | ---: |
| 成功 / 提交 | 5 / 5 | 5 / 5 |
| 每条输入 / 输出 | 131072 / 1024 | 131072 / 1024 |
| L3 命中占输入 | 90.00% | 90.00% |
| **Mean TTFT（ms）** | **4812.44** | **4128.76** |
| **Mean TPOT（ms）** | **7.289** | **7.198** |
| Mean E2E（ms） | 12268.94 | 11492.43 |
| Mean ITL（ms，原生表） | 30.2 | 29.6 |
| **双机输出吞吐（tok/s）** | **387.55** | **414.72** |
| **平均每卡输出（tok/s/卡，除以 16）** | **24.22** | **25.92** |
| 平均接受长度 AL | 4.173 | 4.136 |
| 严格草稿接受率 | 3901 / 6140 = 63.53% | 3887 / 6195 = 62.74% |
| 测量窗口（s） | 13.2111 | 12.3455 |

**适用范围**。这是服务和通道预热后、前缀数据从 SSD 回读的结果。第一次回读预热 `mcr` 只生成 16 个 token，平均 TTFT **25700.4 ms**，期间有两个 rank 的预取明显更晚，日志中也有延迟建链。冷启动首批不满足 7 秒，不能用上表预测它。正式两轮都重新清了 L1/L2，并换了后缀，保留同一组 SSD 前缀。

[第一轮逐请求数据](evidence/mcf1-rows.csv) · [第二轮逐请求数据](evidence/mcf2-rows.csv) · [P 运行参数](evidence/P-server-info.json) · [D 运行参数](evidence/D-server-info.json) · [首次回读原始表](evidence/mcr-native-1.txt) · [全部证据](evidence)

<details>
<summary>查看两轮 AISBench 原始时延表和吞吐表的终端截图</summary>

![mcf1 时延](evidence/mcf1-native-1.png)

![mcf1 吞吐](evidence/mcf1-native-2.png)

![mcf2 时延](evidence/mcf2-native-1.png)

![mcf2 吞吐](evidence/mcf2-native-2.png)

</details>

**如何复测**。新环境从第 1 步开始。已经完成第 4 步预热的同事从第 5 步开始。核心命令如下，`run_cfg.py` 负责指定模型、输入输出长度、并发和请求速率，第 6 步给出完整前后操作。

```bash
export PHASE=formal NUM=5 FORMAL_TAG=103
CFG_ONLY=1 bash bench.sh mcf1 5 5 formal
ais_bench "$PWD/mcf1/run_cfg.py" --mode perf --debug \
  --num-warmups 0 --work-dir "$PWD/mcf1" 2>&1 | tee mcf1.log
```

这里和第 6 步是同一轮，执行一次即可。要同时核对服务计数，请直接使用第 6 步的完整命令。

### 如何证明命中了 SSD

| 核对项 | mcf1 | mcf2 |
| --- | ---: | ---: |
| 清 L1/L2 后 Master 中的 key 数 | 34556 | 37692 |
| 正式请求前 Store DRAM（B） | 0 | 0 |
| 正式请求前 Store 文件占用（B） | 1768933376 | 1929103360 |
| 8 个 P worker 的 read_bytes 增量（B） | 1265541120 | 1248964608 |
| 回包汇总 device / host / storage（token） | 0 / 0 / 589824 | 0 / 0 / 589824 |
| P 端存储命中计数增量（token） | 589824 | 589824 |
| P 端实际预取计数增量（token） | 589824 | 589824 |
| D 端生成计数增量（token） | 5120 | 5120 |

回包里的后端名称显示 N/A。后端类型由两端的 `/server_info` 和启动日志确认，命中层级由回包、计数和 I/O 一起确认。截图是把原生输出表逐字回显到终端后截取的。原生时延表保留一位小数，表头更高精度的结果由逐请求时间点复算。吞吐看第二张表的 `Output Token Throughput`，第一张表的 `OutputTokenThroughput` 描述单请求速率。

**读计数时注意**。Master 在加载模型前做过小对象探针，累计入队和完成计数之间保留了 304 的历史差值。两轮使用各自的前后快照，按窗口核对，不用累计入队数推断命中。

**还有一项管理接口告警**。两轮各有 5 次 D 端 `/abort_request` 返回 HTTP 401。它和推理端点是两套统计。正式请求均成功，逐条生成 1024 个 token，窗口结束时队列为空。该配置没有验证取消请求功能，上线前应另行核对 Router 到 Worker 的管理鉴权。

## 复测前先对齐场景

两台机器各用 8 张 NPU。P 端负责预填充，D 端负责解码。客户端和 Router 在 D 机。每轮 5 个请求同时发出，每条输入 131072 个 token，生成 1024 个 token。验收要求 **5/5 成功，整批输入 90% 从 P 机的 SSD 读回，平均 TTFT < 7000 ms，平均 TPOT < 20 ms**。所有时延都以客户端收到的流式响应为准。

| 一条请求经过哪里 | 实际工作 | 怎样核对 |
| --- | --- | --- |
| AISBench → Router | 客户端只访问 D 机回环地址的 31153 | 每条输入、输出长度和失败数 |
| P 端 HiCache → Mooncake Store | Store 从 P 本地 SSD 回读前缀 KV，P 计算剩余输入 | 清 L1/L2 前检查 Master 的 DRAM 占用为 0、有磁盘对象。清后再核对每条 storage 和读盘增量 |
| P → D | Mooncake Transfer Engine 把 KV 送到 D，TENT 选择 MemFabric 的 device_urma，底层走 UBoE | 两端服务参数、引擎日志、D 端实际生成 5120 个 token |
| D → Router → AISBench | 流式返回生成结果 | 原生时延表、请求时间点、吞吐窗口 |

这里有两个容易混淆的名字。SGLang 的跨机参数和 P 端存储参数都填 `mooncake`。Store JSON 中的 `protocol: ascend` 指 Mooncake 采用的设备协议。日志里看到 MemFabric 是 TENT 调用了下层传输实现。Master 管理对象位置和副本，只在 P 机启动一次。HiCache 的 L1 是 NPU 显存，L2 是主机内存，L3 是外接 Store。Store 自己也有内存层，所以看到 storage 命中还要核对 SSD 证据。

### 1. 两机准备代码和环境

两机均使用 [Ascend/sglang release/20261215 的 176f884](https://github.com/Ascend/sglang/tree/176f8847eb0f25a8f8c2e25c5c98e218778797f9)。该分支已含 [#1508](https://github.com/Ascend/sglang/pull/1508)，不需要另打补丁。准备好 DeepSeek-V4.1-Flash-1017 权重和 tokenizer、CANN 9.2、ATB、PyTorch / torch-npu 2.13、sgl-kernel-npu 2026.11.0.post4、Mooncake 0.3.14（带 Store 和 MemFabric 的构建）、MemFabric Hybrid 1.5.0.dev20261127。D 机还要有 sgl-router 0.1.0 和独立的 AISBench 3.1.0 环境。

先确认两端容器能读到各自的 `/etc/hccn.conf` 中的 8 个设备地址。业务网必须双向可达，除了 P 的 31151、31155 和 D 的 31152，还要允许 Mooncake 和进程协商的动态端口。不要把 Master 和 Router 管理端口暴露到外网。SSD 目录选 P 机本地 NVMe 的全新空目录。复测包解压到每个终端都能访问的本机目录 `$HOME/mc13`，确保该目录下直接包含 serve.sh。以下命令在专用测试实例上操作，清缓存会影响该实例的全部请求。

```bash
set -eo pipefail
mkdir -p "$HOME/mc13" && cd "$HOME/mc13"
git init -q "$HOME/sglang-mc13"
git -C "$HOME/sglang-mc13" fetch --depth 1 https://github.com/Ascend/sglang.git 176f8847eb0f25a8f8c2e25c5c98e218778797f9
git -C "$HOME/sglang-mc13" checkout --detach FETCH_HEAD
read -rp 'P 业务网 IP > ' P_HOST
read -rp 'D 业务网 IP > ' D_HOST
read -rp '本机业务网卡名 > ' NIC_IFNAME
read -rp '本机模型绝对路径 > ' MODEL_PATH
read -rp 'P 本地 SSD 空目录，D 回车 > ' L3_DIR
SGLANG_REPO="$HOME/sglang-mc13"
for k in P_HOST D_HOST NIC_IFNAME MODEL_PATH L3_DIR SGLANG_REPO; do
  printf 'export %s=%q\n' "$k" "${!k}"
done >local.env
source local.env
test -f "$MODEL_PATH/config.json"
test -r /etc/hccn.conf
```

### 2. 完整启动配置

下面五个文件是完整的服务端配置，展开可直接复制。下载复测包后可直接用包内同名文件。两端分别生成自己的 `tent.json`，只有 P 生成 `store.json`。

<details>
<summary><code>init.sh</code></summary>

```bash
set -eo pipefail

: "${SGLANG_REPO:?SGLang checkout directory}" "${MODEL_PATH:?model directory}"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH=$SGLANG_REPO/python:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 XDG_CACHE_HOME=$PWD/cache
unset HCCL_HOST_SOCKET_PORT_RANGE
```

</details>

<details>
<summary><code>mcenv.sh</code></summary>

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
lib=$(python3 -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("mooncake").origin).parent.parent)')
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$lib/memfabric_hybrid/lib:$lib/mooncake:$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1 MF_DEVICE_URMA_ENABLE_UBOE=1 MF_HYBM_USE_VMM_SEGMENT=1 MF_LOG_LEVEL=2
export MF_PROTOCOL=device_urma MF_STORE_PROTOCOL=device_urma MF_TRANSFER_TIMEOUT=10000
export MC_USE_TENT=1 MC_TENT_CONF="$PWD/tent.json"
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0 
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS ASCEND_MF_STORE_URL ASCEND_MF_TRANSFER_PROTOCOL
ulimit -c 0
```

</details>

<details>
<summary><code>configure.py</code></summary>

```python
"""Generate role-local Mooncake config files. No service or remote access."""
import json
import os
import sys
from pathlib import Path

role, = sys.argv[1:]
if role not in ("prefill", "decode"):
    raise SystemExit("Use prefill or decode")
ip = os.environ["P_HOST" if role=="prefill" else "D_HOST"]
tent = {
    "metadata_type":"p2p", "rpc_server_hostname":ip, "rpc_server_port":0, "log_level":"info",
    "transports":{"memfabric":{"enable": True}, **{n: {"enable":False} for n in
        "ascend_direct rdma tcp shm gds hp_tcp fabric mnnvl nvlink".split()}},
    "policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}],
}
Path("tent.json").write_text(json.dumps(tent,indent=2)+"\n")
if role=="prefill":
    path = Path(os.environ["L3_DIR"]).resolve()
    path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):
        raise SystemExit("Use a new empty SSD directory for a new run")
    store = {
        "master_server_address":"127.0.0.1:31482", "local_hostname":ip,
        "metadata_server":"P2PHANDSHAKE", "protocol":"ascend",
        "global_segment_size":"2gb", "local_buffer_size":134217728,
        "extra_backend_tag":"mc13ssd1", "enable_ssd_offload":True,
        "ssd_offload_path":str(path),
    }
    Path("store.json").write_text(json.dumps(store,indent=2)+"\n")
```

</details>

<details>
<summary><code>master.sh</code></summary>

```bash
#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./mcenv.sh
exec mooncake_master --rpc_address=127.0.0.1 --rpc_port=31482 \
  --metrics_host=127.0.0.1 --metrics_port=31483 --enable_offload=true \
  --offload_on_evict=true --eviction_high_watermark_ratio=0.000001 \
  --eviction_ratio=1 --offloading_queue_limit=300000 --default_kv_lease_ttl=5000
```

</details>

<details>
<summary><code>serve.sh</code></summary>

```bash
#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")"
source ./init.sh
export BASE=$PWD
if [[ ! -s admin.key ]]; then (umask 077; set -C; openssl rand -hex 24 >admin.key);fi
export SGLANG_ADMIN_API_KEY=$(cat admin.key)
export P_PORT=31151 D_PORT=31152 ROUTER_PORT=31153 BOOTSTRAP_PORT=31155
source ./mcenv.sh
export MOONCAKE_LOCAL_HOSTNAME=$([[ $1 == prefill ]] && echo "$P_HOST" || echo "$D_HOST")
export TRANSFER=mooncake
export HCCL_DETERMINISTIC=strict
ROLE=${1:?pass prefill, decode, or router}
P_HOST=${P_HOST:?set P_HOST}
D_HOST=${D_HOST:?set D_HOST}
NIC_IFNAME=${NIC_IFNAME:-}

[[ "$P_HOST" != "$D_HOST" ]] || { echo 'Expected two hosts' >&2; exit 2; }
MODEL_PATH=${MODEL_PATH:-}
SGLANG_REVISION=176f8847eb0f25a8f8c2e25c5c98e218778797f9
CONTEXT_LEN=${CONTEXT_LEN:-139264}

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
if [[ ${SYNC_DEBUG:-0} == 1 && $ROLE != router ]]; then export ASCEND_LAUNCH_BLOCKING=1; fi
show() { printf ' %q' "$@"; printf '\n'; }
if [[ $ROLE == router ]]; then
  cmd=(sgl-router --model-id dsv4 --no-tokenizer
      --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT"
      --host 127.0.0.1 --port "$ROUTER_PORT"
      --request-timeout-secs 3600 --stream-idle-timeout-secs 3600
      --stale-request-timeout-secs 7200 --retry-max-attempts 1)
  show "${cmd[@]}"
  [[ ${DRY_RUN:-0} != 1 ]] || exit 0
  exec "${cmd[@]}"
fi

[[ $ROLE == prefill || $ROLE == decode ]]
: "${MODEL_PATH:?set MODEL_PATH}" "${NIC_IFNAME:?set NIC_IFNAME}"
test -f "$MODEL_PATH/config.json"
test -r /etc/hccn.conf || { echo 'Expose the local UBoE device addresses at /etc/hccn.conf' >&2; exit 1; }
[[ "$(git -C "$SGLANG_REPO" rev-parse HEAD)" == "$SGLANG_REVISION" ]] || { echo "Expected $SGLANG_REVISION"; exit 1; }
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=300 HCCL_OP_EXPANSION_MODE=AIV ACL_DEVICE_SYNC_TIMEOUT=300
export HCCL_SOCKET_IFNAME="$NIC_IFNAME" GLOO_SOCKET_IFNAME="$NIC_IFNAME"
export HCCL_BUFFSIZE=400 STREAMS_PER_DEVICE=32 TRANSFORMERS_VERBOSITY=error
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0 SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DSV4_GRAPH_MAX_SEQ="$CONTEXT_LEN"


export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-$BASE/cannbot_cache}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$BASE/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$BASE/triton_cache}
export CCACHE_DIR=${CCACHE_DIR:-$BASE/ccache}
export CCACHE_TEMPDIR=${CCACHE_TEMPDIR:-$CCACHE_DIR/tmp}
[[ ${DRY_RUN:-0} == 1 ]] || mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR" "$CCACHE_TEMPDIR"

common=(--model-path "$MODEL_PATH" --served-model-name dsv4
    --context-length "$CONTEXT_LEN" --page-size 128 --trust-remote-code --device npu
    --attention-backend dsv4 --enable-dp-lm-head --watchdog-timeout 9000
    --kv-cache-dtype auto --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}'
    --reasoning-parser deepseek-v4 --language-model-only --disaggregation-transfer-backend "$TRANSFER"
    --tp-size 8 --attn-dp-size 8 --nccl-port 31157 --base-gpu-id 0
    --max-total-tokens 524288 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph)

spec=(--speculative-algorithm DSPARK --speculative-draft-attention-backend ascend
    --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5)

if [[ $ROLE == prefill ]]; then
  export SGLANG_HICACHE_HOST_MEM_BACKEND=acl
  export MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS=true MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=2
  test -s "$PWD/store.json"
  export SGLANG_HOST_IP="$P_HOST" DEEPEP_HCCL_BUFFSIZE=2048
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${P_DISPATCH:-150}
  export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
  role=(--host "$P_HOST" --port "$P_PORT" --disaggregation-mode prefill
      --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" --disable-decode-cuda-graph
      --mem-fraction-static "${P_MEM_FRACTION:-0.87}" --max-running-requests "${P_MAX_RUNNING:-64}"
      --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" --chunked-prefill-size "${P_CHUNK:-32768}"
      --max-prefill-tokens 131072 --load-balance-method round_robin --ep-dispatch-algorithm static
      --enable-hierarchical-cache --hicache-io-backend kernel_ascend --hicache-mem-layout layer_first
      --hicache-ratio 2.0 --hicache-storage-backend mooncake --hicache-storage-backend-extra-config "@$PWD/store.json" --hicache-write-policy write_through
      --hicache-storage-prefetch-policy wait_complete)
else
  export SGLANG_HOST_IP="$D_HOST" DEEPEP_HCCL_BUFFSIZE=1800
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${D_DISPATCH:-150}
  export SGLANG_NPU_USE_MULTI_STREAM=1
  role=(--host "$D_HOST" --port "$D_PORT" --disaggregation-mode decode
      --disable-radix-cache --prefill-max-requests 1 --chunked-prefill-size -1
      --mem-fraction-static "${D_MEM_FRACTION:-0.84}" --max-running-requests "${D_MAX_RUNNING:-64}"
      --cuda-graph-bs-decode 1 2 4 6 8 12)
fi

moe=(--ep-size 8 --moe-a2a-backend ascend_ops
     --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}')
cmd=(python3 -m sglang.launch_server "${common[@]}" "${role[@]}" "${moe[@]}" "${spec[@]}")
printf 'revision=%s role=%s transfer=%s NIC=%s MoE=%s sync=%s\n' \
  "$SGLANG_REVISION" "$ROLE" "$TRANSFER" "$NIC_IFNAME" ascend_ops "${SYNC_DEBUG:-0}"
show "${cmd[@]}"
[[ ${DRY_RUN:-0} != 1 ]] || exit 0
python3 - <<'PY'
import importlib.util, os, pathlib
spec=importlib.util.find_spec('sglang')
if not spec or not spec.origin: raise SystemExit("Cannot resolve sglang")
path=pathlib.Path(spec.origin).resolve()
print("sglang import:", path, flush=True)
if not path.is_relative_to((pathlib.Path(os.environ["PYTHONPATH"].split(":")[0])/"sglang").resolve()):
    raise SystemExit("sglang import does not match the checkout")
PY
exec "${cmd[@]}"
```

</details>

### 3. 按顺序启动，四个终端保留日志

**P1 · Master**。Master 的内存驱逐水位专为验证 SSD 设置。此配置会主动迁走内存副本，不建议直接沿用到日常服务。

```bash
cd "$HOME/mc13" && source local.env
python3 configure.py prefill
findmnt -T "$L3_DIR" && df -h "$L3_DIR"
bash master.sh 2>&1 | tee master.log
```

**P2 · Prefill**。确认 Master 可访问再启动。

```bash
cd "$HOME/mc13" && source local.env
curl -fsS http://127.0.0.1:31483/metrics | grep '^master_key_count '
bash serve.sh prefill 2>&1 | tee prefill.log
```

**D1 · Decode**。D 端关闭 radix cache，不另外接 L3。

```bash
cd "$HOME/mc13" && source local.env
python3 configure.py decode
bash serve.sh decode 2>&1 | tee decode.log
```

**D2 · Router**。等两端均 ready，再启动 Router。

```bash
cd "$HOME/mc13" && source local.env
for u in "$P_HOST:31151" "$D_HOST:31152"; do
  curl --noproxy '*' -fsS "http://$u/ready" || exit 1
  curl --noproxy '*' -fsS "http://$u/server_info" | python3 -c '
import json,sys
s=json.load(sys.stdin)
for k in ("disaggregation_mode","disaggregation_transfer_backend","hicache_storage_backend","enable_hierarchical_cache","page_size","tp_size","attn_dp_size"):
    print(k,s.get(k))'
done
bash serve.sh router 2>&1 | tee router.log
```

### 4. D3 · 用原生 AISBench 预热

在和 Router 共用回环网络的 AISBench 环境运行。模型路径要能在客户端读到，必要时覆盖 `MODEL_PATH`。数据来自 [GSM8K](https://github.com/openai/grade-school-math) 多道题目拼接成的一条长文本（包内 first.jsonl），经模型 tokenizer 编码后循环拼接，切成固定 ID 序列。这是合成的定长性能负载，不评估解题正确率。配置使用 CustomDataset 读取样本索引。适配器负责发送固定 ID 与保留分层缓存、投机字段，发压、计时和汇总由 AISBench 完成。直接把 ID 解码回文本再请求，重新分词可能改变长度。

```bash
cd "$HOME/mc13" && source local.env
set -eo pipefail
command -v ais_bench
export PYTHONPATH="$PWD:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export NO_PROXY="127.0.0.1,localhost,$P_HOST,$D_HOST"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
curl -fsS http://127.0.0.1:31153/readyz
python3 prepare.py
bash bench.sh mcs 1 1 small
python3 audit.py mcs
bash bench.sh mcp 5 5 prime
python3 audit.py mcp
```

先核对短请求确实生成了 32 个 token，再看预热的 5 条是否全部为 131072 输入、16 输出。HTTP 200 单独不能证明 P→D 交接成功。首次运行可能有算子编译。上面两步均不计入正式窗口。首次预热后还要等后台写回结束，本次短请求和 5 条长请求的 `backuped_tokens_total` 合计为 656384。

**做一次回读预热**。当前分支第一次查到存储命中后才导出对应的 Prometheus 计数。先在 P3 清本地缓存，让 D3 发一次和正式样本前缀相同、后缀不同的短输出请求。此批也不计入正式结果。

```bash
# P3
cd "$HOME/mc13" && source local.env
python3 state_mc.py prime-clear prefill.log
```

```bash
# D3
FORMAL_TAG=102 bash bench.sh mcr 5 5 replay
python3 audit.py mcr
```

### 5. P3 · 排除 L1、L2 和 Store 内存命中

每轮正式测试前都执行。等待 Master 还有对象、磁盘占用大于 0 且内存分配为 0，确认服务空闲、指标稳定后，只清当前 P 实例的 L1 和 L2。脚本仅对测试目录里的 bucket 文件发出回收页缓存的建议，保留磁盘对象，不清系统全局缓存。

```bash
cd "$HOME/mc13" && source local.env
python3 state_mc.py flush prefill.log | tee mcf1-before.txt
```

### 6. D3 · 正式发压

接着第 4 步的客户端终端运行。下面的 `CFG_ONLY=1` 只生成配置，直接调用 `ais_bench` 那一行才是发压命令。并发 5，样本 5，request_rate=0，关闭 AISBench 自带预热。没有后台流量时才比较服务计数差值。两次测试要用不同的输出目录和不同的后缀首 ID，防止第二次多命中第一次的后缀。

```bash
export PHASE=formal NUM=5 FORMAL_TAG=103
caseid=mcf1
CFG_ONLY=1 bash bench.sh "$caseid" 5 5 formal
for u in "$P_HOST:31151" "$D_HOST:31152"; do
  curl -fsS "http://$u/metrics" >"$caseid/${u##*:}.before"
done
ais_bench "$PWD/$caseid/run_cfg.py" --mode perf --debug \
  --num-warmups 0 --work-dir "$PWD/$caseid" 2>&1 | tee "$caseid.log"
for u in "$P_HOST:31151" "$D_HOST:31152"; do
  curl -fsS "http://$u/metrics" >"$caseid/${u##*:}.after"
done
python3 audit.py "$caseid" | tee "$caseid-audit.txt"
python3 verify90.py "$caseid" 5 5
python3 accept.py "$caseid"
```

**回 P3 查看读盘增量**。先记录第一轮结束值，再按第 5 步单独清一次本地缓存。第二轮在 D3 重复第 6 步，把 `caseid` 改为 `mcf2`、`FORMAL_TAG` 改为 `104`。第二轮结束后再保存一次 P 端计数。

```bash
python3 state_mc.py status prefill.log | tee mcf1-after.txt
python3 state_mc.py flush prefill.log | tee mcf2-before.txt
```

D3 跑完第二轮后回 P3 执行。

```bash
python3 state_mc.py status prefill.log | tee mcf2-after.txt
```

**离线校验**。把 P 端的 `mcf1-before.txt`、`mcf1-after.txt` 和第二轮对应的两个文件复制到 D3 操作目录，运行 `python3 check_ssd.py mcf1 mcf2` 查看两轮 Store 和读盘差值。要先检查包里的原始结果，可直接执行下面两条命令。

```bash
python3 accept.py evidence/mcf1 evidence/mcf2
python3 check_ssd.py evidence/mcf1 evidence/mcf2
```

### 7. 看懂结果

- **前缀命中**。4 条各命中 118784，1 条命中 114688，合计 589824 / 655360 = 90%。单条比例不完全一致。每个前缀按 4096 token 分块对齐。逐条检查 device=host=0 且 cached=storage，再要求 P 端 `storage_prefetch_hit_tokens_total` 增量为 589824。
- **SSD 回读**。把预热后 Store 内存副本已清空的记录、磁盘对象、窗口内 8 个 P worker 的 `read_bytes` 增量和逐条 storage 放在一起看。读盘字节包含底层 I/O 开销，不能直接换算成命中 token 数。若某个指标缺失，不能仅凭配置宣称 SSD 达标。
- **时延和吞吐**。每条 TPOT 为 (E2E − TTFT) / 1023，再对 5 条取均值。双机输出吞吐为 5120 / (最后完成时间 − 最早发出时间)，每卡按 P+D 共 16 张卡折算。单批并发结果不代表长时间稳态容量。
- **投机解码**。AL 是请求级平均接受长度的均值。严格草稿接受率用总接受草稿数除以总提案数。没有关闭投机的同负载对照，不能由 AL 直接推算加速比。

### 8. 这次哪些配置影响复测

1. **主机内存注册**。前期在旧基线上，`--hicache-ratio 1.5` 触发过 `HalHostRegister` 失败和 Mooncake Store `-600`。单独复现时，C2 indexer scale 每层 6144 × 256 B = 1.5 MiB。改成 8192 页后为 2 MiB，3 张卡独立通过缓冲区注册和读写校验。本轮用 `--hicache-ratio 2.0`，确认实际为 8192 页。模型、页数或池容量改变后要重新核对，比例 2.0 本身不保证对齐。
2. **确保最后几个对象落盘**。小样中 2304 个对象一度只有 2000 个完成落盘。开启 `MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS=true` 后，另一次 165 个对象的小样在 Master 上显示内存 0 B、磁盘 10.31 MiB，抽查 5 个仅有 LOCAL_DISK 副本的对象均读回正确。正式验收仍以各自的测量记录为准。[Mooncake 分层存储参数说明](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md)
3. **按生效值解释配置**。P 启动值 `--chunked-prefill-size 32768`，Attention DP8 后服务回报每个 rank 为 4096。P 的 `--ep-dispatch-algorithm static` 是分发算法。两端运行时都是 `enable_eplb=false`、`init_expert_location=trivial`、冗余专家数 0，没有载入定制专家布局。
4. **不要把管理接口和推理请求混算**。对照 D 端生成计数、客户端实际输出和 HTTP 状态，发生输出截断、失败或未清空队列时停止验收。不要把管理密钥放进命令日志或提交到仓库。

<details>
<summary>历史对照和场景边界</summary>

[旧版复测包](https://github.com/AkiYangDev/sglang/tree/13644058db3e8b4cda9046a154b1ceb497646138) 的 P→D 用 Ascend 传输后端，L3 直接用 file。当时两轮平均 TTFT 为 4667.38 和 4732.23 ms，TPOT 为 7.285 和 7.223 ms。旧版在 P 端移植过 #1508。当前方案已切到包含该修复的正式分支。源码、内存配置和链路同时发生了变化，两组结果不能单独归因于 Mooncake。

[#10 的纯 P 场景](https://github.com/AkiYangDev/sglang/issues/10) 直连 P，仅返回一个 token，没有这里的跨机交接和持续解码。两个场景的 TTFT 不能直接横向比较。

</details>
