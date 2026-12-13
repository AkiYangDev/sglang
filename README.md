## 完整启动命令和测试命令

**执行顺序**　P 机启动 Prefill → D 机启动 Decode 和 Router → D 机发预热请求 → P 机清本地缓存 → D 机跑 AISBench。每台机器各用 8 张 Ascend NPU。跑完一轮，先回 P 机清缓存，再发第二轮。

[下载脚本、截图和原始表格](https://github.com/AkiYangDev/sglang/archive/refs/heads/issue-assets/hicache-1p1d-128k-90-20261213.zip) · [在线查看文件](https://github.com/AkiYangDev/sglang/tree/issue-assets/hicache-1p1d-128k-90-20261213) · [直接看测试结果](#先看结果)

### 1. 两台机器各准备一次

下面用 Bash。服务容器需要 CANN 9.2、ATB、PyTorch 和 torch-npu 2.13、sgl-kernel-npu 2026.11.0.post4、MemFabric Hybrid 1.5.0.dev20261127 及匹配的模型依赖。D 机另需 `sgl-router 0.1.0`。压测终端使用 AISBench 3.1.0 环境，和 D 机 Router 共享本机网络。脚本不包含权重或驱动。

这两轮使用同一对机器，另一对机器尚未实测。换机器时，先看 [preflight.py](preflight.py) 打印的版本和挂载信息。检查只覆盖本地配置，能否跨机搬运 KV 要看后面的短请求。

在每台机器新建一个工作目录。两端的 P、D 地址填成同一对业务网 IP。网卡名和绝对路径按当前机器填。P 机的 L3 目录必须是这次测试专用的本地 SSD 目录，使用全新的空目录。D 机不使用 L3 路径。

```bash
set -eo pipefail
git clone --depth 1 --single-branch --branch issue-assets/hicache-1p1d-128k-90-20261213 \
  https://github.com/AkiYangDev/sglang.git "$HOME/pd90"
cd "$HOME/pd90"
sha256sum -c SHA256SUMS

read -rp 'P 机业务网 IP > ' P_HOST
read -rp 'D 机业务网 IP > ' D_HOST
read -rp '本机业务网卡名 > ' NIC_IFNAME
read -rp '本机模型绝对路径 > ' MODEL_PATH
read -rp 'P 机专用 SSD 目录，D 机直接回车 > ' L3_DIR
SGLANG_REPO="$HOME/sglang-pd90"
for name in P_HOST D_HOST NIC_IFNAME MODEL_PATH L3_DIR SGLANG_REPO; do
  printf 'export %s=%q\n' "$name" "${!name}"
done >local.env
source local.env

test ! -e "$SGLANG_REPO" || { echo "请换一个新的源码目录"; exit 1; }
git init -q "$SGLANG_REPO"
git -C "$SGLANG_REPO" fetch --depth 1 https://github.com/Ascend/sglang.git \
  b4507d7a679b0a772b9590dba3f24b1f7533194e
git -C "$SGLANG_REPO" checkout --detach FETCH_HEAD
test -f "$MODEL_PATH/config.json"
test -r /etc/hccn.conf
ip -br addr show "$NIC_IFNAME"
```

本次用 UBoE 传跨机 KV。容器需要能看到本机 8 张卡的设备网卡地址。若缺 `/etc/hccn.conf`，先核对宿主机的设备地址，再将本机的配置只读挂载到对应容器。两台机器各用自己的配置。保留原有 HCCL 拓扑文件。P、D 之间要能访问服务端口 31151、31152，P 的引导端口 31155、配置服务端口 24670，以及本次进程实际分配的通信端口。Router 只监听 D 机回环地址 31153。

### 2. P 机终端一，启动 Prefill

只有 P 机应用下面的补丁。它把 [Ascend/sglang #1508](https://github.com/Ascend/sglang/pull/1508) 的五个运行时文件改动移到本次固定版本上。D 机保留原版。已含该修复的新版本不要重复打补丁。

```bash
cd "$HOME/pd90" && source local.env
set -eo pipefail
git -C "$SGLANG_REPO" apply --check "$PWD/pr1508.patch"
git -C "$SGLANG_REPO" apply "$PWD/pr1508.patch"
mkdir -p "${L3_DIR:?请指定测试专用 SSD 目录}"
findmnt -T "$L3_DIR"
df -h "$L3_DIR"
source ./init.sh
python3 preflight.py prefill
bash serve.sh prefill 2>&1 | tee prefill.log
```

等 P 完成预热并出现 `The server is fired up and ready to roll!`。服务日志里还应有 `Creating storage backend 'file'`。保留终端，后续清缓存另开一个终端。

### 3. D 机终端一和终端二，分别启动 Decode 和 Router

终端一启动 Decode，等 8 个 DP rank 都完成预热。

```bash
cd "$HOME/pd90" && source local.env
set -eo pipefail
source ./init.sh
python3 preflight.py decode
bash serve.sh decode 2>&1 | tee decode.log
```

终端二启动 Router。

```bash
cd "$HOME/pd90" && source local.env
set -eo pipefail
bash serve.sh router 2>&1 | tee router.log
```

### 4. D 机终端三，生成输入并预热

在已安装 AISBench 的环境执行。若使用独立压测容器，确保工作目录和模型目录在相同路径可见，并且该容器能访问 D 机的 `127.0.0.1:31153`。三个预热步骤依次检查短请求、把 5 条长前缀写入 L3、预热其余连接。这些请求都不进入正式计时。

```bash
cd "$HOME/pd90" && source local.env
set -eo pipefail
python3 -c 'import ais_bench.benchmark as b; print(b.__version__)'
curl --noproxy '*' -fsS http://127.0.0.1:31153/readyz
python3 preflight.py client
python3 prepare.py
bash bench.sh smoke 1 1 small
python3 audit.py smoke
bash bench.sh prime7 5 5 prime
python3 audit.py prime7
bash bench.sh links 3 3 small
python3 audit.py links
```

检查短请求实际输出 32 个 token，5 条长请求各输入 131072、输出 16。请求返回 HTTP 200 仍有可能只生成 0 个 token，遇到这种情况先排查 KV 传输。

### 5. P 机终端二，清空 L1/L2，保留 L3

**每轮正式测试前都执行一次。只在独占的 P 实例上运行。** 这会清掉该实例所有请求的本地前缀缓存。等脚本打印 `L1/L2 flushed, retaining L3` 和保留的文件数，再去 D 机发请求。如果提示正在写入，等写完再执行。

```bash
cd "$HOME/pd90" && source local.env
python3 flush.py clear-local cold-files
```

### 6. D 机终端三，正式测试

`bench.sh` 的四个位置参数依次是结果目录名、请求数、并发上限、阶段。正式阶段固定输入 131072、输出 1024、`request_rate=0`、流式返回。每次使用新目录名。

**第一轮**

```bash
cd "$HOME/pd90" && source local.env
set -eo pipefail
FORMAL_TAG=103 bash bench.sh formal7 5 5 formal
python3 audit.py formal7 | tee formal7-audit.txt
python3 verify90.py formal7 5 5
python3 accept.py formal7
```

**第二轮**　先回 P 机重复第 5 步。下面把后缀的第一个 token 从 103 换成 104，避免读到第一轮刚写入的整个后缀。

```bash
cd "$HOME/pd90" && source local.env
set -eo pipefail
FORMAL_TAG=104 bash bench.sh formal8 5 5 formal
python3 audit.py formal8 | tee formal8-audit.txt
python3 verify90.py formal8 5 5
python3 accept.py formal8
```

只想核对这次已经跑完的两轮时，下载解压后在资料目录执行 `python3 accept.py evidence/formal7 evidence/formal8`。这条命令只用 Python 标准库，不需要 NPU。

<details>
<summary>展开查看完整启动脚本，含环境变量、P 和 D 的 launch_server 参数、Router 命令</summary>

以下是资料包中的 [init.sh](init.sh) 和 [serve.sh](serve.sh)。前面的启动命令已经调用了它们。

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

```bash
#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")"
source ./init.sh
export BASE=$PWD
if [[ ! -s admin.key ]]; then (umask 077; set -C; openssl rand -hex 24 >admin.key);fi
export SGLANG_ADMIN_API_KEY=$(cat admin.key)
export P_PORT=31151 D_PORT=31152 ROUTER_PORT=31153 BOOTSTRAP_PORT=31155
unset ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE
export MF_DEVICE_URMA_ENABLE_UBOE=1 MF_HYBM_USE_VMM_SEGMENT=1 MF_LOG_LEVEL=2
export TRANSFER=ascend
export HCCL_DETERMINISTIC=strict
ROLE=${1:?pass prefill, decode, or router}
P_HOST=${P_HOST:?set P_HOST}
D_HOST=${D_HOST:?set D_HOST}
NIC_IFNAME=${NIC_IFNAME:-}

[[ "$P_HOST" != "$D_HOST" ]] || { echo 'Expected two hosts' >&2; exit 2; }
MODEL_PATH=${MODEL_PATH:-}
SGLANG_REVISION=b4507d7a679b0a772b9590dba3f24b1f7533194e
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
if [[ $ROLE == prefill ]]; then
  git -C "$SGLANG_REPO" apply --reverse --check "$PWD/pr1508.patch"
fi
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
export ASCEND_MF_STORE_URL=${ASCEND_MF_STORE_URL:-tcp://$P_HOST:24670}
export ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL:-device_urma}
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
  export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=${L3_DIR:?persistent local directory on SSD}
  export SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=42949672960
  export SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=32212254720
  mkdir -p "$SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"
  export SGLANG_HOST_IP="$P_HOST" DEEPEP_HCCL_BUFFSIZE=2048
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${P_DISPATCH:-150}
  export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
  role=(--host "$P_HOST" --port "$P_PORT" --disaggregation-mode prefill
      --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" --disable-decode-cuda-graph
      --mem-fraction-static "${P_MEM_FRACTION:-0.84}" --max-running-requests "${P_MAX_RUNNING:-64}"
      --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" --chunked-prefill-size "${P_CHUNK:-32768}"
      --max-prefill-tokens 131072 --load-balance-method round_robin --ep-dispatch-algorithm static
      --enable-hierarchical-cache --hicache-io-backend kernel_ascend --hicache-mem-layout layer_first
      --hicache-ratio 1.5 --hicache-storage-backend file --hicache-write-policy write_through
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

<details>
<summary>展开查看 AISBench 实际入口、配置生成和计时参数</summary>

[bench.sh](bench.sh) 按 [base.py](base.py) 生成每一轮的 `run_cfg.py`。使用原生 AISBench 的 perf 模式、流式接收和 DefaultPerfMetricCalculator。[请求适配器](ais_token_ids.py) 继承 VLLMCustomAPI，按样本编号发送固定 token ID，保留回包中的缓存和投机字段。计时点、传输和汇总走 AISBench 原有流程。

```bash
#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${P_HOST:?}" "${D_HOST:?}" "${MODEL_PATH:?}"
export NO_PROXY=127.0.0.1,localhost,"$P_HOST","$D_HOST"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD:${PYTHONPATH:-}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
set -u
caseid=$1
n=$2
c=$3
export PHASE=$4 NUM=$n
case "$PHASE" in
small) len=1024;out=32;;
prime) len=131072;out=16;;
formal) len=131072;out=1024;;
*) exit 2;;
esac
[[ $caseid =~ ^[a-zA-Z0-9_]+$ ]]
((n>=c && c>=1 && n<=10 && len>=128 && len<=1000000 && out>0 && out<=1024))
exec 9>ais.lock
flock -n 9
mkdir "$caseid"
export AIS_CASE=$caseid INPUT_LEN=$len
python3 - "$n" "$c" "$len" "$out" <<'PY'
import json,os,sys
from pathlib import Path
n,c,l,o=map(int,sys.argv[1:])
dst=Path(os.environ['AIS_CASE']).resolve()
data=dst/'samples.jsonl'
data.write_text(''.join(json.dumps(dict(question=str(i),answer='',max_out_len=o))+'\n' for i in range(n)))
s=Path('base.py').read_text()
for a,b in [('128k1k-fixed-ids','pooled90'),('__SAMPLES__',str(data)),('__MODEL__',os.environ['MODEL_PATH']),('batch_size=448,',f'batch_size={c},'),('host_port=30000,','host_port=31153,'),('max_out_len=1024,',f'max_out_len={o},')]:
 assert s.count(a)==1,a
 s=s.replace(a,b)
(dst/'run_cfg.py').write_text(s)
PY
[[ ${CFG_ONLY:-0} == 1 ]] && exit 0
curl --max-time 10 -sfS http://127.0.0.1:31153/v1/models
for u in $P_HOST:31151 $D_HOST:31152;do curl --max-time 10 -fsS http://$u/metrics >"$caseid/${u##*:}.before";done
python3 -c 'from ais_bench.benchmark.cli.main import main;main()' "$PWD/$caseid/run_cfg.py" --mode perf --debug --num-warmups 0 --work-dir "$PWD/$caseid" 2>&1 | tee "$caseid.log"
for u in $P_HOST:31151 $D_HOST:31152;do curl --max-time 10 -fsS http://$u/metrics >"$caseid/${u##*:}.after";done
```

</details>

## 先看结果

**两轮都达标。** 每轮 5 条请求同时发出，每条输入 131072 个 token，生成 1024 个。两轮最慢的一条也在 4.881 秒内收到了首 token。10 条请求全部完成。

| AISBench 测量窗口 | 成功 / 提交 | L3 命中 | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) | 双机输出 (tok/s) | 平均每卡输出 (tok/s/卡) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 第一轮 formal7 | 5 / 5 | 90.00% | 4667.38 | 7.285 | 12119.42 | 403.40 | 25.21 |
| 第二轮 formal8 | 5 / 5 | 90.00% | 4732.23 | 7.223 | 12120.88 | 403.73 | 25.23 |

验收看客户端平均首 token 延迟 **TTFT < 7000 ms** 和首 token 之后的平均每 token 耗时 **TPOT < 20 ms**。表里的毫秒数来自 AISBench 逐请求时间点，原生终端表显示到 0.1 ms。两轮都计入了 Router、P 端预填、跨机 KV 交接和 D 端生成。

以第一轮为例，5 条请求共生成 5120 个 token。从最早发出请求到最后一条生成结束，经过 12.6921 秒，所以双机输出吞吐是 5120 ÷ 12.6921 ≈ 403.40 tok/s。P 和 D 各 8 卡，按全部 16 卡折算是 25.21 tok/s/卡。只用 D 的 8 卡作分母，两轮分别是 50.43 和 50.47 tok/s/卡。

| 窗口 | 峰值并发 | 平均并发 | Mean ITL (ms) | 平均接受长度 AL | 正确草稿 / 提议草稿 | 严格草稿接受率 | 验证次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| formal7 | 5 | 4.7744 | 29.8 | 4.110 | 3879 / 6235 | 62.21% | 1247 |
| formal8 | 5 | 4.7788 | 29.2 | 4.070 | 3868 / 6295 | 61.45% | 1259 |

为什么 ITL 接近 30 ms，TPOT 只有 7 ms？DSPARK 一次验证可以输出多个 token。客户端看到的是一批一批到达的流式数据。ITL 描述到达间隔，TPOT 把首 token 之后的时间平摊给剩余 1023 个 token。本次目标约束的是 TPOT。AL 取各请求返回的 `spec_accept_length` 均值，接受率用两项草稿计数直接相除。没有做关闭投机的对照，不能据此计算投机加速比。

两轮沿用同一对热服务，每轮只有一批 5 条。第二轮重新清缓存，换了后缀，保留相同的前缀。这里能说明该负载下的时延和吞吐，不能据此推断长期稳定性、最大并发或峰值吞吐。

## 90% 到底命中了哪一层

一条请求到达 P 端时，已有的 KV 可以放在三个地方。

| 回包字段 | KV 所在位置 | 本轮怎么处理 |
| --- | --- | --- |
| `device` | L1，NPU 显存 | 正式请求前清空 |
| `host` | L2，P 机主机内存（DDR） | 和 L1 一起清空 |
| `storage` | L3，外部存储接口 | 本次用 P 机本地 NVMe 上的 file 后端，保留预热写入的文件 |

拿第一条请求举例。预热时 P 算过一段 131072 token 的输入。正式请求沿用前 118784 个 token，从下一位开始换内容。P 从 L3 取回前缀，余下 12288 个 token 需要新算。它把后续生成需要的 KV 交给 D，D 继续输出，AISBench 一直计时到最后。

每轮里有 4 条这样的请求。第 5 条共享 114688 个 token，需要新算 16384 个。**90% 是整批按输入 token 加权的结果**，单条分别为 90.625% 和 87.5%。

```text
输入总数     5 × 131072                 = 655360
L3 命中      4 × 118784 + 1 × 114688   = 589824
新增预填     655360 − 589824            =  65536
命中率       589824 ÷ 655360            = 90.00%
```

**这里最容易踩的坑是把“造出的相同前缀”直接当成“服务读回的 KV”。** 前一轮用 3 条 118016 和 2 条 117888，输入侧也正好是 90%。实际 5 条都只读回了 114688，命中率只有 87.5%。尽管 TTFT 是 4959.2 ms、TPOT 是 7.2 ms，这轮没有计入验收。根据当时 P 日志中每次处理 4096 个 token 的现象，复测改用了 29 和 28 个完整的 4096 token 块，并给每条请求独立的前缀标识。4096 是本次配置下的实测粒度，换配置后要重新查回包。

### 怎样排除 L1、L2 和系统页缓存的干扰

1. 预热结束后等写入计数和文件数稳定。只对独占的 P 实例执行 `POST /flush_cache?timeout=30`。保留 L3 文件，检查清理返回值。
2. 对这次专用目录内的文件逐个执行 `fsync` 和 `POSIX_FADV_DONTNEED`。这是向系统请求释放文件页，不能单凭这一步断言读了 SSD。没有清整台机器的页缓存。
3. 两轮的逐请求回包都是 `device=0`、`host=0`，`storage` 合计都是 589824。P 端独立的 `storage_prefetch_hit_tokens_total` 增量同样是 589824。
4. P 端 8 个调度进程的 `read_bytes` 每轮增加 619073536 字节，约 590.39 MiB。底层 NVMe 读扇区折算分别增加 590.39 和 590.74 MiB。盘计数包含同盘其他读操作，用来交叉核对。命中比例按 token 计算。

[第一轮读盘计数](evidence/formal7-io.txt) · [第二轮读盘计数](evidence/formal8-io.txt) · [P 端文件后端及页大小日志](evidence/prefill-excerpts.txt)

回包的 `storage_backend` 字段没填，所以审计图的 `source` 列显示 N/A。`storage` 有实际数值。file 后端由 P 的启动日志确认。这次测到的是 SSD 文件回读，未单测 DDR 命中，也没有给出 Mooncake Store 的性能。

## 原始终端截图

前两张分别是 AISBench 原生时延表和吞吐表，第三张是 `audit.py` 读取逐请求回包和 P 端指标后的终端输出。截图来自保存的原始终端输出回放，保留了完整表头、单位和各列数值。下方的文本与 CSV 可以直接核对。

### 第一轮

![第一轮原生时延表](evidence/formal7-native-1.png)

![第一轮原生吞吐表](evidence/formal7-native-2.png)

![第一轮分层命中审计](evidence/formal7-audit.png)

[时延原文](evidence/formal7-native-1.txt) · [吞吐原文](evidence/formal7-native-2.txt) · [原生 CSV](evidence/formal7-aisbench.csv) · [逐请求时间和接受率计数](evidence/formal7-rows.csv) · [回包字段摘录](evidence/formal7-usage.jsonl)

<details>
<summary>展开第二轮的三张截图和原始数据</summary>

![第二轮原生时延表](evidence/formal8-native-1.png)

![第二轮原生吞吐表](evidence/formal8-native-2.png)

![第二轮分层命中审计](evidence/formal8-audit.png)

[时延原文](evidence/formal8-native-1.txt) · [吞吐原文](evidence/formal8-native-2.txt) · [原生 CSV](evidence/formal8-aisbench.csv) · [逐请求时间和接受率计数](evidence/formal8-rows.csv) · [回包字段摘录](evidence/formal8-usage.jsonl)

</details>

## 换机器时，优先核对这三处

**P 和 D 各自做什么。** 单机脚本只有一个 `launch_server`，监听回环地址。做双机 1P1D 需要两个独立实例。P、D 都是 TP8、Attention DP8、EP8。P 开 HiCache 并用 `write_through` 让首轮前缀写入存储，`wait_complete` 等待存储预取。D 关闭 radix cache，避免 D 端本地命中影响判断。两端用 `ascend_ops`，Prefill 走 `alltoallv`，Decode 走 `low_latency`。上下文设为 139264，能容纳输入和 1024 个输出 token。

**跨机传输和 L3 存储分开检查。** [#10](https://github.com/AkiYangDev/sglang/issues/10) 的纯 P 命令直连 P，生成一个 token。这次客户端通过 D 机上的 Router 调用 `/v1/completions`。请求先交给 P，KV 经 Ascend MemFabric 的 `device_urma` 传到 D，底层启用 UBoE。P 读写 L3 用的是 `file`，不需要启动 Mooncake Master。原先的 Mooncake 配置在这套环境中出现过 TCP 地址解析失败。改用上述配置后，4 MiB 跨机校验收到的 4194304 个字节全部一致。其他网络拓扑应先确认本机支持的链路。

**同一个基线提交，两端工作区有一处区别。** 基线是 [Ascend/sglang b4507d7](https://github.com/Ascend/sglang/tree/b4507d7a679b0a772b9590dba3f24b1f7533194e)。旧代码给 P 端的一类 KV 页只分配了 128 字节，实际每页有 128 个槽位、每个槽位占 320 字节，需要 40960 字节。短请求触发设备到主机备份时，缓冲区无法按目标形状展开。P 端移植了 [#1508 的运行时改动](https://github.com/Ascend/sglang/commit/49be7eddbc091b26a34cb5708863c13d5eb48d02)，补齐页大小计算，保留四维索引布局，并给行宽不同的 DSPARK 草稿滑窗缓存单独分配空间。[补丁](pr1508.patch) 保留了基线原有的 DCP 检查。D 端没有应用该补丁。这里记录的是这套组合的实测，无法单独算出该补丁带来的性能变化。

### 复测时常见的三个问题

| 看到的现象 | 怎么查 |
| --- | --- |
| 输入一样，为什么没有读 SSD？ | 先看每条回包的 device、host、storage。若仍命中显存或 DDR，检查是否在 P 上清过 L1/L2。若 storage 为 0，先核对预热写入计数、目录与实际挂载，再检查前缀 token ID。 |
| 启动写了容量限制，为什么日志没有开启淘汰？ | 本次版本中 `40GiB` 没有被正确解析。脚本用字节数 `42949672960`，启动日志确认了容量上限和 `32212254720` 字节的最小剩余空间。 |
| D 日志里为什么有 401？ | 正式两轮 D 端共记录 10 次 `/abort_request` 鉴权失败。生成接口全部完成，AISBench 逐条确认输出 1024 个 token，D 端生成计数每轮也各增加 5120。取消请求的管理链路仍需单独核对鉴权，不能据本次结果判断取消功能可用。 |

**关于数据集。** [prepare.py](prepare.py) 读取 [first.jsonl](first.jsonl) 的一条长样本。它由多道 GSM8K 题目拼接而成。脚本用本地模型 tokenizer 编码后重复、切片，并校验语料 SHA256。[ais_token_ids.py](ais_token_ids.py) 给 5 条样本分配不同的首 token，预热与正式请求保留相同前缀。这个合成负载便于精确控制长度和复用率。重复文本可能影响投机接受率，换成真实业务文本后需重新测量。
