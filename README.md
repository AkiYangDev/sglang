**纯 P｜128K 输入、1 token 输出、总命中率 90%、平均 TTFT < 7 秒。** 两台各 8 卡。P 机客户端直连 P 的 `/generate`，P 返回首 token，D 待机。每批并发 8，连续 5 批，共 40 条。主测要求这 90% 全部从 Mooncake Store 的 SSD 回读。

## 1. 启动配置

[全部脚本](./) · [P 生效配置](evidence/P-server-info.json) · [D 生效配置](evidence/D-server-info.json)

DeepSeek-V4.1-Flash-1017，CANN 9.2，[Ascend/sglang release/20261215 · 176f884](https://github.com/Ascend/sglang/tree/176f8847eb0f25a8f8c2e25c5c98e218778797f9) 原版，**两端都不用打补丁**。下表列出本次实测值。

| 角色 | 启动参数 |
| --- | --- |
| 两端各 8 卡 | TP8、Attention DP8、EP8，页大小 128，DSPARK，`--disaggregation-transfer-backend mooncake` |
| P · Prefill | 端口 31151，`--mem-fraction-static 0.87 --chunked-prefill-size 32768`，每 rank 生效 4096 |
| P · 三级缓存 | `--enable-hierarchical-cache --hicache-ratio 2.0 --hicache-storage-backend mooncake`，P 本机启动 Master，SSD 在 P 机 |
| D · Decode | 端口 31152，`--mem-fraction-static 0.84 --disable-radix-cache`，D 不另接 Store |


**启动顺序**　P1 启动 Master → P2 启动 Prefill → D1 启动 Decode。两端就绪后在 P3 发压，无需启动 Router。

<details>
<summary>首次部署 · 两机下载复测包、准备环境和填写 local.env</summary>

两端分别在空目录 `$HOME/mc10` 解压本包。

准备好 DeepSeek-V4.1-Flash-1017 权重和 tokenizer、CANN 9.2、ATB、PyTorch / torch-npu 2.13、sgl-kernel-npu 2026.11.0.post4、Mooncake 0.3.14（带 Store 和 MemFabric 的构建）、MemFabric Hybrid 1.5.0.dev20261127。本场景无须启动 Router，直连脚本只用 Python 标准库。

先确认两端容器能读到各自的 `/etc/hccn.conf` 中的 8 个设备地址。业务网必须双向可达，除了 P 的 31151、31155 和 D 的 31152，还要允许 Mooncake 和进程协商的动态端口。请将服务和管理端口限制在测试网络。SSD 目录选 P 机本地 NVMe 的全新空目录。复测包解压到每个终端都能访问的本机目录 `$HOME/mc10`，确保该目录下直接包含 serve.sh。以下命令在专用测试实例上操作，清缓存会影响该实例的全部请求。

```bash
set -eo pipefail
cd "$HOME/mc10"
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

</details>

<details>
<summary>启动命令 · 按终端顺序执行，保留服务日志</summary>

**P1 · Master**。Master 的内存驱逐水位专为验证 SSD 设置。此配置会主动迁走内存副本，不建议直接沿用到日常服务。

```bash
cd "$HOME/mc10" && source local.env
python3 configure.py prefill
findmnt -T "$L3_DIR" && df -h "$L3_DIR"
bash master.sh 2>&1 | tee master.log
```

**P2 · Prefill**。确认 Master 可访问再启动。

```bash
cd "$HOME/mc10" && source local.env
curl -fsS http://127.0.0.1:31483/metrics | grep '^master_key_count '
bash serve.sh prefill 2>&1 | tee prefill.log
```

**D1 · Decode**。D 端关闭 radix cache，不另外接 L3。

```bash
cd "$HOME/mc10" && source local.env
python3 configure.py decode
bash serve.sh decode 2>&1 | tee decode.log
```

</details>

<details>
<summary>完整启动配置 · init.sh、mcenv.sh、configure.py、master.sh、serve.sh</summary>

下载包已包含以下五个文件，按需展开核对。两端分别生成自己的 `tent.json`，只有 P 生成 `store.json`。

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

</details>

## 2. 测试命令

先等两端 `/ready` 返回 200，再在 P 机服务容器中新开终端，进入解压目录。**第二条 Python 命令是 SSD 验收**，第一条保留缓存作对照。仅在独占实例执行，`--flush-local` 会清整个 P 服务的 L1/L2。

```bash
set -eo pipefail
cd "$HOME/mc10" && source local.env
python3 direct10.py --p90 --seed 121402 | tee aligned10.log
python3 direct10.py --p90 --seed 121403 --flush-local | tee forced10.log
```

脚本通过 Python 标准库调用 SGLang 原生流式 HTTP 接口，每次先预置 8 条，再发正式请求。固定 rank、缓存清理和逐条分层统计由脚本完成。这里不经过 AISBench。需要原生 AISBench 测跨机传输和解码，请看 [#13](https://github.com/AkiYangDev/sglang/issues/13)。

## 3. 测试结果

**SSD 回读平均 TTFT 为 4.60 秒，40 条全部成功，达到 7 秒目标。** 显存组作为对照单列。两组均为热服务，首批预置不计入。

[SSD 原始日志](evidence/forced10.log) · [SSD 终端截图](evidence/forced10.png) · [显存对照日志](evidence/aligned10.log) · [显存终端截图](evidence/aligned10.png)

| 客户端指标 | SSD 回读验收 | 显存命中对照 |
| --- | ---: | ---: |
| 正式请求成功 / 失败 | 40 / 0 | 40 / 0 |
| 输入总量（token） | 5242880 | 5242880 |
| device / host / storage（token） | 0 / 0 / 4718592 | 4718592 / 0 / 0 |
| **Mean TTFT（ms）** | **4599.37** | **3331.61** |
| P95 TTFT（ms） | 5330.28 | 4062.82 |
| Mean E2E（ms） | 4599.43 | 3331.69 |
| Mean TPOT（ms） | 不适用 | 不适用 |
| 8 卡输入吞吐，含命中（tok/s） | 227567.92 | 305513.90 |
| 每卡输入吞吐，含命中（tok/s/卡） | 28445.99 | 38189.24 |
| 8 卡未命中输入吞吐（tok/s） | 22756.79 | 30551.39 |
| 8 卡输出吞吐（tok/s） | 1.736 | 2.331 |
| 每卡输出吞吐（tok/s/卡） | 0.217 | 0.291 |

TTFT 从发出 HTTP 请求到收到首 token，E2E 到流结束。只有 1 个输出 token，没有第二个 token 可计算 TPOT。吞吐由逐请求时间戳复算，分母为五批各自从最早发出到最晚完成的时长之和，SSD 为 23.039 秒，对照为 17.161 秒。单卡均按 8 卡均摊。

如果把批间等待、清缓存等时间也计入，从第一批发出到最后一批完成，SSD 用时 73.774 秒，输入吞吐 71067.09 tok/s，显存对照用时 17.705 秒，输入吞吐 296120.52 tok/s。原日志里对照组用后一种口径，强制组吞吐留空。**两组使用不同随机种子，表中差值不能直接当成一次 SSD 操作的耗时。**

### 90% 怎么构造，怎么确认读了 SSD？

脚本生成 8 份独立的随机 token ID 序列，给每个 DP rank（处理请求的并行实例）预置一份。接下来每批分给每个 rank 一条请求，保留它各自的前缀并换掉后缀。每批同时发 8 条，等全部结束再开始下一批。预置的 8 条不计入结果。每条预期命中量按 4096 token 对齐，前四批各复用 118784，最后一批各复用 114688。整批命中率为 `8 × (4 × 118784 + 114688) / (40 × 131072) = 90%`。这是合成性能负载，不评价回答质量。

| 批次 | 每条复用 token | 本批 storage 增量 | P worker 读盘增量（B） | 平均 TTFT（ms） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 118784 | 950272 | 1938620416 | 4359.10 |
| 2 | 118784 | 950272 | 1946177536 | 4536.40 |
| 3 | 118784 | 950272 | 1955147776 | 4334.39 |
| 4 | 118784 | 950272 | 1948303360 | 4442.86 |
| 5 | 114688 | 917504 | 1877884928 | 5324.07 |

每批开始前确认 Master 上 `master_allocated_bytes=0`、落盘文件占用大于 0，保留 Store 对象，只清 P 实例的 L1/L2。对测试 bucket 使用 `POSIX_FADV_DONTNEED` 建议回收页缓存。每条返回 `storage_backend=MooncakeStore`、`device=host=0`，且 `storage=cached_tokens`。服务端 `storage_prefetch_hit_tokens_total` 增量合计 4718592，8 个 P worker 的 `read_bytes` 合计增加 9666134016 B。读盘字节只作交叉验证，包含 I/O 开销。

[未通过的第一版数据](evidence/natural10.log) 用 922、922、922、921、921 页分配五批前缀。首批有 8 条只命中 114688 个 token，整体为 89.4922%，即使平均 TTFT 小于 7 秒也未计入达标结果。上面两组已按分块边界重新实测。

## 4. 怎么验证结果

在 P3 运行 `python3 verify10.py aligned10.log forced10.log`。对照组应全部命中 device，强制组每条命中都来自 storage。复用服务时换两个新的 seed 和日志名，避免预置时已经命中上一次的前缀。截图取自原始日志末尾六行的终端回显。

若只核对包内数据，不用启动模型，在解压目录运行以下命令。

```bash
python3 verify10.py evidence/aligned10.log evidence/forced10.log
```

直连测试和 P 服务应在同一个容器和 PID 命名空间内。默认从当前目录的 `prefill.log` 获取进程号。复用 #13 热服务时，先停掉其他请求，把 `direct10.py`、`state10.py` 和 `verify10.py` 放进 P 的原服务目录，在那里执行第 2 节，沿用服务的 `admin.key`、`local.env` 和 `prefill.log`。密钥仅保留在服务端。

### 为什么双机部署只统计 P 端 8 卡？

P（Prefill）读入提示词，D（Decode）负责继续生成。本场景只要首 token，客户端从 P 机直接调用 P 的 `/generate`，P 采样后就返回。两机各 8 卡，D 只检查就绪状态，测试前后 D 的请求计数均为 29、生成计数均为 10496。

### Mooncake 用在哪两处？

| 位置 | 启动参数 | 作用 |
| --- | --- | --- |
| P 和 D | `--disaggregation-transfer-backend mooncake` | 当请求需要交给 D 时，由 Mooncake Transfer Engine 跨机传 KV。#13 实际经过这一步，#10 的纯 P 请求在 P 返回。 |
| 仅 P | `--enable-hierarchical-cache --hicache-storage-backend mooncake` | 通过 Mooncake Store 保存和回读前缀 KV。D 端关闭 radix cache，D 的 `hicache_storage_backend` 为 `null` 符合预期。 |

举个例子，连续两次让模型阅读同一份长文档，末尾的问题不同。文档开头相同的 token 可以复用第一次计算的 Key 和 Value（KV）。**L1** 在 NPU 显存，**L2** 在 SGLang 管理的主机内存，**L3** 在 Mooncake Store。L1、L2 都淘汰后，P 可以从 Store 读回 KV，再算新问题。Store 自己也能存内存副本，所以回包里看到 `storage` 还要核对落盘和读盘记录。

底层名称有时不同。`kernel_ascend` 负责本机 NPU 与 Host 搬运，`store.json` 的 `protocol: ascend` 指设备协议，TENT 选用 MemFabric 的 `device_urma`，走 UBoE。`SGLANG_HICACHE_MOONCAKE_REUSE_TE=0` 表示 Store 单独使用引擎。两处 SGLang 后端仍都选 Mooncake。

**不用改源码。** 两端均使用 [Ascend/sglang release/20261215 的 176f884](https://github.com/Ascend/sglang/tree/176f8847eb0f25a8f8c2e25c5c98e218778797f9)，已包含 [#1508](https://github.com/Ascend/sglang/pull/1508) 对 V4.1 HiCache 主机缓存的支持，涉及压缩 KV、索引缓存和投机模型的主机内存分配。旧流程里的 `git apply` 不用执行。复测脚本独立放在包内。

> **为什么要主动驱逐内存副本？**　启动配置里的 `master.sh` 把驱逐高水位设为 `0.000001`，同时设置 `--eviction_ratio=1`，目的是让测试对象尽快落到 SSD。日常服务不要照搬这两个参数，也不要周期性清缓存。本文的 SSD 数字只对应这套独占验收环境，未测默认水位的性能。

### 结果不符时先查什么

| 现象 | 检查方法 |
| --- | --- |
| `ready` 连不上 | 检查服务绑定的业务网 IP、双向可达性和进程日志。确认读取的是两台机器各自的 `local.env`。 |
| 注册主机内存失败，返回 `-600` | 本次 `--hicache-ratio 1.5` 对应的 C2 scale 缓冲为 1.5 MiB，改到 2.0 时为 2 MiB 并通过注册。先核对实际页数和内存余量，不要盲目加比例。 |
| `storage=0` 但总命中很高 | 看 `device` 和 `host`。上层已命中时无需去 L3 取数据。 |
| 清理前一直有 Store 内存副本 | 检查 SSD 目录、写回计数和部分 bucket 刷盘配置，等后台写入完成。不要绕过检查。 |
| 读不到 8 个 worker | 确认 `P_LOG` 指向本次启动的独立日志，且脚本能读取服务进程的 I/O 计数。 |

[旧版单机 L1、L2、L3 对照和双机示例](legacy.md) 保留供查阅。旧示例只做过模拟验证，端口、参数和数据分配均与上面不同，请不要混用。
