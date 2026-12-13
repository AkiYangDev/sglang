> 历史资料，仅供查阅。以下脚本和参数来自旧版。实测的双机配置、命令与结果见 [Issue #10](https://github.com/AkiYangDev/sglang/issues/10)。

## 双机 16 卡怎么测纯 P

两台机器各用 8 张卡。**先在 P 机启动 Mooncake Master 和 Prefill，再到 D 机启动 Decode。两端就绪后，回到 P 机跑压测。** 如果只想在单机上对比 L1、L2、L3，直接看[单机启动步骤](#怎么启动)。

这轮测 DeepSeek-V4.1-Flash，输入 131072 个 token，输出 1 个。压测脚本直接请求 P 端的 `/generate`，由 P 完成采样并返回首 token。D 保持待机，计时不含 Router、跨机 KV 交接和 Decode。**16 卡是部署规模，TTFT 反映的是 P 端 8 卡的表现。**

多前缀场景的验收目标是总命中率 90%、平均 TTFT 小于 7 秒。 脚本做过本地参数检查和模拟 HTTP 测试，双机加载模型、Mooncake 回读和实际耗时还没在 昇腾 上验证。

### 两台机器各准备一个目录

两端用同一版 SGLang 和权重，先[核对容器环境](#先核对容器里的版本)。P 端需要支持 [`answered_by_prefill`](#先检查版本能否直连-p)。把下面三个文件放在同一个目录，拷到两台机器。每次新开终端，都进本机同一个容器，切到这个目录。

- `run.sh` 用下面折叠框里的代码，负责询问路径和网卡、选择 P 或 D。
- [`start-legacy.sh`](#完整启动脚本) 负责启动服务，自动生成 `tent.json` 和 P 端的 `mooncake.json`。
- [`check-hicache.py`](#完整验证脚本) 在 P 机发请求、统计耗时和分层命中。

<details>
<summary>展开复制 run.sh</summary>

```bash
#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
export MASTER_PORT=50051
case "${1:-}" in
  master) export ROLE=prefill CACHE_LEVEL=3; exec bash start-legacy.sh master ;;
  p) export ROLE=prefill CACHE_LEVEL=3 SERVER_PORT=31420 ;;
  d) export ROLE=decode CACHE_LEVEL=1 SERVER_PORT=31421 ;;
  test)
    log="p90-$(date +%Y%m%d-%H%M%S)-$$.log"
    echo "测试日志 $PWD/$log"
    python3 -u check-hicache.py --port 31420 --p90 2>&1 | tee "$log"
    exit 0 ;;
  *) echo '用法  bash run.sh master | p | d | test' >&2; exit 2 ;;
esac

ask_value() {
    local key="$1" prompt="$2" default="$3" value
    read -r -p "$prompt [$default] > " value
    printf -v "$key" '%s' "${value:-$default}"
    export "$key"
}
echo "正在配置本机 $ROLE，路径请填容器内绝对路径，回车采用方括号里的值。"
ask_value BASE '可写工作目录，存日志和缓存' "${BASE:-/srv/sglang-legacy}"
ask_value MODEL_PATH '模型目录，包含 config.json' "${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017}"
ask_value SGLANG_PATH 'SGLang 仓库的 python 目录' "${SGLANG_PATH:-$BASE/checkout/python}"
if command -v ip >/dev/null; then ip -br -4 addr || true; fi
ask_value PD_IF '本机通信网卡名' "${PD_IF:-}"
ask_value NODE_IP '该网卡的本机 IPv4 地址，不带掩码' "${NODE_IP:-}"
if [[ $ROLE == prefill ]]; then
    export PREFILL_IP="$NODE_IP"
    grep -E '^Huge(Pages_Free|pagesize)' /proc/meminfo || true
    ask_value MC_STORE_HUGEPAGE_SIZE 'P 机已预留的 Store 大页规格' "${MC_STORE_HUGEPAGE_SIZE:-2MB}"
else
    ask_value PREFILL_IP '对端 P 机的通信 IPv4 地址' "${PREFILL_IP:-}"
fi
echo "本机 $NODE_IP，P 机 $PREFILL_IP，开始预检。"
bash start-legacy.sh --preflight
echo '预检完成，开始加载模型。实际日志见下面的 Service log。请保持本终端运行。'
exec bash start-legacy.sh serve
```

</details>

### 按顺序开五个终端

| 顺序 | 终端 | 命令 | 什么时候继续 |
| --- | --- | --- | --- |
| 1 | P 机 ① | `bash run.sh master` | Master 监听本机 50051 端口后继续。同容器已有可复用的 Master 就跳过这步 |
| 2 | P 机 ② | `bash run.sh p` | P 开始加载模型后，就可以启动 D |
| 3 | D 机 ① | `bash run.sh d` | D 端开始加载模型后，另开终端检查就绪状态 |
| 4 | D 机 ② | `curl -fsS http://127.0.0.1:31421/ready && echo READY` | 看到 `READY`，回到 P 机 |
| 5 | P 机 ③ | `bash run.sh test` | 脚本先查本机 31420 的 P 服务，再发压测请求 |

**D 机要填两次 IP。** 先填 D 自己的地址，最后问到「对端 P 机的通信 IPv4 地址」时填 P 的地址。比如两台机器的 `ip -br -4 addr` 显示 P 用 `eth1`、D 用 `eth2`，就按下表的顺序填。示例 IP 换成实际能互通的地址，去掉 `/24` 等掩码。

| 运行位置 | 本机网卡 | 本机 IP | 对端 P 机 IP |
| --- | --- | --- | --- |
| P 机 | `eth1` | `192.0.2.10` | 脚本自动填本机地址 |
| D 机 | `eth2` | `192.0.2.11` | `192.0.2.10` |

路径填容器里的绝对路径。模型目录下要有 `config.json`，SGLang 路径填到仓库的 `python` 目录。P 机的大页规格按宿主机实际预留值填，默认 `2MB`。

前三个终端保持运行。模型加载日志写在各自终端打印的 `Service log` 里。服务还在加载时，等它就绪后重试第 4 或第 5 步即可。下文的[手动启动命令](#在两端启动)和这里的 `run.sh` 二选一。

### 怎么看测试结果

P 机先给 8 个 DP rank 各发一条不同的底稿，不计入均值。随后每批并发 8 条，共 5 批。在 P 机脚本目录下打开 `p90-*.log`，看最后一条 JSON。`target_met=true` 表示这轮总命中率和平均 TTFT 都达标。

| 指标 | 日志字段 |
| --- | --- |
| 请求完成情况 | `n=40`，`failures=0` |
| 逐条命中长度与整批命中率 | `mismatches=0`，整批 `hit_pct=90` |
| 平均首 token 延迟 | `ttft_avg_ms < 7000` |
| Mooncake 回读量 | `layer_tokens.storage` 是数量，`storage_input_pct` 是占全部输入的百分比 |

**即使 `hit_pct=90`，也可能一条请求都没读过 Mooncake。** NPU 和 Host 命中都算在总数里。 要确认某条请求读过 L3，看这条记录的 `storage > 0`。启动日志里的 `Mooncake store warmup successfully.` 只说明 Store 完成了预热。

[90% 的构造和统计口径](#16-卡-1p1d-纯-p-测试) · [单独验证 L3 回读](#怎么验证缓存命中) · [常见问题](#常见问题)

## 二级池化和三级池化有什么区别？

HiCache 池化的是 **KV Cache**。模型第一次读一段输入时，会在 Prefill 阶段算出这段输入的 Key 和 Value。后续请求如果开头的 token 序列相同，就可以复用这部分计算结果。即使两个问题的答案完全不同，前面相同的文档也能复用。

**二级池化（L1 + L2）** 把 NPU 显存和主机内存都用来缓存 KV。L1 在 NPU 的 HBM 里，计算时可以直接用。L2 是 SGLang 在主机 DRAM 里管理的 Host 缓存。NPU 需要腾空间时，已经备份到 L2 的 KV 可以从 L1 淘汰。下次再用到，SGLang 就从 Host 把它搬回 NPU。

**三级池化（L1 + L2 + L3）** 在这两层之外又接了一个存储后端。这份脚本接的是 Mooncake Store。SGLang 可以把 Host 中的 KV 写入 Mooncake。之后即使 L2 也腾出了这块空间，Mooncake 里仍可能保留一份。命中时，SGLang 先把它读回 Host，再搬到 NPU。

### 同一份 32K 文档，隔一段时间再问一次

假设给 DeepSeek 发了两条请求，前面的系统提示和文档完全相同，共 32K 个 token，只有末尾的问题变了。

```text
第一次  [相同的系统提示和文档，共 32K token]  请列出文档里的性能问题。
第二次  [相同的系统提示和文档，共 32K token]  哪些问题会影响首 token 延迟？
```

两次提问之间，服务又处理了很多其他文档。表里只看那段公共前缀，新问题仍要做 Prefill。

| 第二次请求到达时 | 二级池化怎么处理 | 三级池化怎么处理 |
| --- | --- | --- |
| L1 还在 | NPU 直接复用 | NPU 直接复用 |
| L1 已淘汰，L2 还在 | Host → NPU | Host → NPU |
| **L1、L2 都已淘汰，三级方案的 L3 仍有副本** | **重新计算这 32K** | **Mooncake → Host → NPU** |
| 所有已配置的层都找不到 | 重新计算 | 重新计算 |

实际请求也可能只命中一部分前缀，剩下的部分仍要做 Prefill。读回 KV 本身有开销，想知道首 token 能快多少，要在相同负载下比较 TTFT。

### 单机只有 NPU 显存和主机内存，为什么也能有三层？

L2 和 L3 可以用同一台机器上的 DRAM。SGLang 管自己的 Host 池，Mooncake 管另一块存储空间。**一段 KV 从 Host 池被淘汰后，仍可能通过 Mooncake 找回来。** 这也是为什么统计里把两者分成 `Host` 和 `Storage`。

| 层级 | 这份脚本里谁管、怎么配 | 命中统计 |
| --- | --- | --- |
| L1 | NPU 上的 KV 池，`--max-total-tokens` 限制 token 容量 | `Device` |
| L2 | SGLang 的 Host 池，`--hicache-ratio 1.1` 设置它相对 Device 池的容量比例 | `Host` |
| L3 | Mooncake Store，`global_segment_size` 用于计算各进程贡献的内存段大小 | `Storage` |

### KV 从哪里读回来？

```mermaid
flowchart LR
    D["L1 · NPU HBM"] <-->|kernel_ascend| H["L2 · Host DRAM"]
    H <-->|读写 KV| C["进程内的 Mooncake Store 客户端"]
    C <-->|TENT + MemFabric| S["L3 · Store 内存段"]
    C -.->|申请空间、查询对象位置| M["Mooncake Master"]
```

实线是 KV 数据经过的路径，虚线是管理请求。Master 负责记录对象位置、分配存储空间。读一段 KV 时，客户端拿到位置后就能去取数据，KV 不经过 Master 中转。

看脚本里的四个名字就能对上这张图。`kernel_ascend` 管 NPU 和 Host 之间的搬运。`mooncake` 选定 L3 后端。Store 配置中的 `ascend` 指定平台接口，底层 MemFabric 用 `MF_STORE_PROTOCOL=device_urma` 选择 昇腾 上的传输协议。

### 什么时候值得多开一层？

- 重复前缀很少，或常用前缀都放得进 HBM，先测 L1。后两层的备份也要消耗带宽。
- 同一批长文档反复访问，NPU 放不下、主机内存放得下，先试 L2。
- 文档隔了很久才会被再次访问，L2 已经留不住，或者多个兼容实例需要共享前缀，再试 L3。单机上要把同等主机内存预算下扩大 L2 的方案也拿来比较。

判断收益时看同一批请求的 TTFT。命中了几千个 token，却等了更久的预取，仍可能比重算慢。

## 启动前要自己准备 `mooncake.json` 和 `tent.json` 吗？

**不用。`CACHE_LEVEL=3` 时脚本自己生成这两份文件，单机 L1、L2 跳过这一步。PD 模式下两端都需要传输配置，只有接了 L3 的 P 端生成 Store 配置。** 旧版 `npu_memcache` 的 `local.json` 不能直接拿来用。 下方的 JSON 示例是给大家核对内容用的，不用复制出来另存。单独运行 `sglang.launch_server` 时，如果还用 `@文件路径` 这种写法，就要提前把文件放到对应位置。

| 脚本生成的文件 | 谁来读 | 里面配了什么 |
| --- | --- | --- |
| `mooncake.json` | SGLang 通过 `--hicache-storage-backend-extra-config "@$STORE_CONFIG"` 读取 | Master 地址、本机 IP、Store 协议、内存段大小和缓存键前缀 |
| `tent.json` | Mooncake 的传输引擎按环境变量 `MC_TENT_CONF` 指定的路径读取 | 本机 RPC 地址、端口选择和 MemFabric 传输规则 |

**L3 启动前要准备什么？** 容器里要能运行 `mooncake_master`、导入 `mooncake.store` 并加载 `libmf_smem.so`。确认宿主机的大页规格和余量，再按实际环境填好工作目录 `BASE`、权重目录 `MODEL_PATH` 和本机通信地址 `NODE_IP`。先起 Master，再做预检和正式启动。

**L3 生成的文件在哪？** `bash start-legacy.sh master` 只启动 Master。`--preflight` 和 `serve` 各自在 `$LOG_DIR`（默认 `$BASE/log`）下新建一个目录。按下方命令顺序运行时，终端会打印两次 `Run directory`。要看服务实际用了哪份配置，打开第二个目录，L3 模式下里面有两份 JSON 和 `service.log`。

要改 L3 容量，在运行预检和正式启动之前设置 `SEGMENT_SIZE`。直接改预检目录里的 `mooncake.json` 不会生效，因为 `serve` 会重新生成一份。

## `--hicache-storage-backend-extra-config` 到底传了什么？

```bash
--hicache-storage-backend mooncake
--hicache-storage-backend-extra-config "@$STORE_CONFIG"
```

第一行让 SGLang 加载 Mooncake Store。第二行给它传连接配置。`$STORE_CONFIG` 是脚本生成的文件路径，Bash 展开变量后，SGLang 收到的值类似 `@/tmp/run/mooncake.json`。SGLang 去掉开头的 `@`，打开后面的文件，按 JSON 读取。文件名里没有 `@`。

举个例子，假设本机通信 IP 是 `192.0.2.11`，脚本生成的 `mooncake.json` 如下。这个 IP 只用于说明，启动时填本机实际地址。

```json
{
  "master_server_address": "127.0.0.1:50051",
  "local_hostname": "192.0.2.11",
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "global_segment_size": "2gb",
  "extra_backend_tag": "dsv41-legacy-tp8-dp8-v1"
}
```

| 字段 | 在这台机器上怎么用 |
| --- | --- |
| `master_server_address` | Store 客户端去哪里找 Master。两个进程在同一个容器里，所以用回环地址。端口要和 Master 的 `--rpc_port` 一致。 |
| `local_hostname` | 每个 Worker 向其他进程通告自己的地址。脚本也把 `MOONCAKE_LOCAL_HOSTNAME` 设成这个值，防止容器里已有的 `LOCAL_HOSTNAME` 覆盖它。 |
| `metadata_server` | `P2PHANDSHAKE` 让传输端直接握手交换元数据。对象分配、位置管理仍由 Master 负责。 |
| `protocol` | Mooncake Store 这一层填 `ascend`。下层 MemFabric 选哪种传输协议由 `MF_STORE_PROTOCOL` 决定，这里用 `device_urma`。 |
| `global_segment_size` | SGLang 用它计算每个 Store 客户端贡献的内存段大小。这里 `2gb` 解析成 2 GiB。 |
| `extra_backend_tag` | 作为缓存键前缀的一部分。需要共享 KV 的实例要用一致的值，换了不兼容的权重或 KV 布局就换一个值，避免读到旧数据。 |

### 8 卡时，`2gb` 对应多少主机内存？

在这版 SGLang 中，开启 Attention DP 后，[缓存控制器](https://github.com/AkiYangDev/sglang/blob/de7055f59645ebe03784b0980e1f222789f468a3/python/sglang/srt/managers/cache_controller.py#L755-L766) 传给存储后端的是 Attention TP 大小。[Mooncake Store](https://github.com/AkiYangDev/sglang/blob/de7055f59645ebe03784b0980e1f222789f468a3/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py#L430-L438) 再用这个值和 PP 计算每个进程的份额。

```text
Attention TP = TP ÷ Attention DP ÷ CP = 8 ÷ 8 ÷ 1 = 1
每个 Store 客户端的内存段 = 2 GiB ÷ (1 × 1) = 2 GiB
8 个客户端都成功挂载时，合计 8 × 2 GiB = 16 GiB
```

这 16 GiB 是按配置推算的主机内存段总量。算整机内存预算还要加上 L2 和进程本身的开销。`--hicache-ratio 1.1` 调的是 L2，改它不会放大 Mooncake 的内存段。

### 整机主机内存够不够？

先给 Store 的大页留出空间，再看剩下的普通内存能不能容纳各个 Worker 的 Host 池和进程开销。具体按宿主机、大页池和容器各自的上限核对。

| 看哪一项 | 怎样算 |
| --- | --- |
| L2 Host 池 | 分别查看 8 个 Worker 的实际 Host 池分配量再求和。DeepSeek-V4.1 有多种 KV 池，单凭 `--max-total-tokens` 推不出精确字节数。 |
| L3 Store 内存段 | 按本例 16 GiB 算，若用 2 MiB 大页，光内存段就要 8192 页。还得看实际可用页数、NUMA 分布和容器 hugetlb 限额。 |
| 其余占用 | 权重加载的临时内存、运行时、通信和其他进程都要留余量。看加载峰值，别只看服务启动后的常驻值。 |

已预留的大页通常已从普通可用内存中扣除。核对 `MemAvailable` 时别把同一批大页再减一次。显式指定 `--hicache-ratio` 后，容量按这个比例申请，内存紧张时先查具体哪块分配失败。

## 怎么启动

这节先跑单机 8 卡。做 1P1D 时，核对完版本就跳到 [16 卡启动步骤](#16-卡-1p1d-纯-p-测试)，不用先起单机服务。

把文末两份脚本分别保存为 `start-legacy.sh` 和 `check-hicache.py`。以下命令在同一个 昇腾 容器内执行。模型服务默认只监听 `127.0.0.1:31420`，三组共用同一批 NPU，一次只跑一组。

| `CACHE_LEVEL` | `--enable-hierarchical-cache` | `--hicache-storage-backend` | 要不要启动 Master |
| --- | --- | --- | --- |
| `1` | 不传 | 不传 | 不需要 |
| `2` | 传 | 不传 | 不需要 |
| `3`（默认） | 传 | `mooncake` | 需要一个可达的 Master |

### 先核对容器里的版本

三个模式都需要匹配的 CANN、PyTorch、torch-npu、SGLang 和 昇腾 算子。L3 还需要能导入 `mooncake.store`、支持 TENT/MemFabric 的 Mooncake，以及 MemFabric Hybrid 和对应设备内核。只装了 Transfer Engine 接口时，先检查是否真的带 Store。

[SGLang 的 Ascend 安装说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx#memfabric-hybrid) 给出的 B060 构建示例使用 `memfabric-hybrid 1.5.0.dev20261127` 和 `mooncake-transfer-engine-memfabric 0.3.14`。这组版本可用于对照。实际要以所用镜像、Python ABI、CANN 和设备内核的配套关系为准。

```bash
python3 -V
python3 -m pip list | grep -Ei '^(sglang|torch|sgl.kernel|mooncake|memfabric)'
npu-smi info
# L3 再检查以下几项
command -v mooncake_master
grep -E 'MemAvailable|HugePages_(Total|Free|Rsvd)|Hugepagesize' /proc/meminfo
for f in /sys/fs/cgroup/memory.{current,max} /sys/fs/cgroup/hugetlb.*.{current,max}; do
  if [[ -r "$f" ]]; then printf '%s  ' "$f"; cat "$f"; fi
done
```

### 终端一 · 只在 L3 时启动 Master

已有同容器 Master 就复用。脚本把 Master 的 RPC 监听地址设为回环地址，适用于同一个网络命名空间。改端口时两端的 `MASTER_PORT` 要一致。

```bash
ROLE=single CACHE_LEVEL=3 MASTER_PORT=50051 bash start-legacy.sh master
```

### 终端二 · 启动 SGLang

把下面的 `CACHE_LEVEL` 改成要测的那组。默认从 `$BASE/checkout/python` 加载 SGLang，安装目录不同时改 `SGLANG_PATH`。工作目录要可写。

```bash
export ROLE=single CACHE_LEVEL=3
export BASE=/srv/sglang-legacy
export MODEL_PATH=/models/DeepSeek-V4.1-Flash-1017
export SGLANG_PATH="$BASE/checkout/python"
if [[ "$CACHE_LEVEL" == 3 ]]; then
  export MASTER_PORT=50051
  export SEGMENT_SIZE=2gb
  export MC_STORE_HUGEPAGE_SIZE=2MB
  read -r -p '本机通信网卡的 IPv4 地址 > ' NODE_IP
  export NODE_IP
fi
bash start-legacy.sh --preflight && bash start-legacy.sh serve
```

`--preflight` 会核对解析后的分层开关、Radix Cache 和存储后端。L3 还检查动态库、通信 IP、Master 端口和 Store JSON。它不会加载模型或实测 KV 读写。正式启动后，到第二个 `Run directory` 查 `version.txt`、`launch.args` 和 `service.log`。后者记录了实际初始化情况。脚本里的 `--skip-server-warmup` 跳过模型请求预热，Mooncake Store 仍然会做自己的预热。

## 怎么验证缓存命中

等服务就绪后，在第三个终端运行。脚本只依赖 Python 标准库，直接访问本机原生 HTTP 服务。若改过 `SERVER_PORT`，记得给验证脚本传相同的 `--port`。

```bash
curl -fsS http://127.0.0.1:31420/ready
python3 check-hicache.py --rank 0
```

默认发两次相同的请求，每次输入 32768 个合成 token，贪心生成 1 个 token。每次运行都会打印 seed，想复现输入可以传 `--seed`。脚本用 `routed_dp_rank` 把两次请求发往同一组，避免 DP8 轮询把它们分开。看 `repeat` 的分层计数就知道这次从哪儿复用了 KV。首轮如果已经命中，不能把它算作冷启动样本。

**怎么单独验证 L2？** 两次连续请求通常还在 L1。想测 Host 回读，在独占的 L2 实例上先用 `--seed 101`，再用不同 seed 在同一 rank 上跑其他前缀，最后重放 `--seed 101`。看最后一次运行的 `first.host` 是否大于 0。间隔太短会命中 Device，太长连 Host 也会淘汰，可以调整中间插入的前缀数量。这里不能用 `/flush_cache`，它会同时清掉 Host。

### 怎么证明 Mooncake 读回了 KV？

> [!WARNING]
> 下一条命令只适合空闲、独占的测试实例。`--flush-local` 会清理整个服务的本地缓存，影响其他请求的热前缀。`--rank 0` 只指定生成请求去哪里，不限制清理范围。默认的两次请求检查不会调用清理接口。

```bash
python3 check-hicache.py --rank 0 --flush-local
```

| 顺序 | 脚本做什么 | 这一步能确认什么 |
| --- | --- | --- |
| 1 | 读 `/metrics`，记下 `sglang:backuped_tokens_total`，然后发送 `first` 和 `repeat` | 记录写入前的基线和本地复用情况。 |
| 2 | 最多等 60 秒，看写入计数是否增长 | 有 KV 备份进了存储层。这是实例汇总计数，单凭它无法判定某条请求命中。计数缺失、重置或不增长时停止，不清缓存。 |
| 3 | 调用 `POST /flush_cache?timeout=30`，确认返回成功 | 该版本重置本地缓存树和 Host 池，保留已写入的 Store 对象。不要调用清空外部存储的接口。 |
| 4 | 把同一组 token 再发一次，查看 `after_flush` | **`storage > 0` 表示这条请求实际复用了 L3 的 KV**。核对 `storage_backend` 为 Mooncake，旧版本不返回后端名时再对照日志。 |
| 5 | 对比三次的首个输出 token ID | 快速发现不一致。单个 token 相同只能作为冒烟检查，不能代替精度评测。 |

`hit_pct` 用响应里的 `cached_tokens / prompt_tokens` 计算，分层计数的单位也是 token。受页对齐和末尾计算的影响，命中数可以略小于输入长度。TTFT 从客户端发起请求计到首个带输出 token 的 SSE 事件，单位 ms。没返回的字段显示 `NOT_OBSERVED`，不补成 0。

源码对应 [本地缓存重置](https://github.com/AkiYangDev/sglang/blob/de7055f59645ebe03784b0980e1f222789f468a3/python/sglang/srt/mem_cache/unified_radix_cache.py#L414-L450)、[清理接口的成功和失败返回](https://github.com/AkiYangDev/sglang/blob/de7055f59645ebe03784b0980e1f222789f468a3/python/sglang/srt/entrypoints/http_server.py#L1022-L1036) 和 [分层命中字段](https://github.com/AkiYangDev/sglang/blob/de7055f59645ebe03784b0980e1f222789f468a3/python/sglang/srt/managers/scheduler_components/output_streamer.py#L86-L114)。使用其他分支时，先确认清理接口的语义。

## 16 卡 1P1D 纯 P 测试

目标是 **128K 输入、1 token 输出、实测总缓存命中率 90%、平均 TTFT < 7 秒**。按两台各 8 卡的 昇腾 写，P 和 D 各一个实例。每端只看见自己的 8 张卡，均为 TP8、Attention DP8、PP1、CP1。P 端接 Mooncake Store。测试前确认 D 端也已就绪。

```mermaid
flowchart LR
    X["压测客户端"] -->|"128K 输入"| P["Prefill · 8 卡"]
    P -->|"流式返回首 token"| X
    P <-->|HiCache| L["Mooncake Store"]
    P -.->|"常规 PD 请求才交接 KV"| D["Decode · 8 卡，纯 P 测试待机"]
```

**测纯 P 时客户端直接访问 P 的 `/generate`。** P 完成前缀匹配、必要的 KV 回读、剩余 Prefill 和首 token 采样。客户端计时包含本机 HTTP、排队、缓存加载、计算和首 token 返回，不包含 Router、P→D 交接或 D 上的后续生成。16 卡是部署规模，这组数据只反映 8 卡 P 的表现。要验收真实 1P1D 请求，还得另走 Router，并查 P、D 两端的交接记录。

### 先检查版本能否直连 P

本例依赖上游 [`answered_by_prefill` 的判断](https://github.com/sgl-project/sglang/blob/dd8b5932d58e054dd7e24fc98e12f1fc9101de36/python/sglang/srt/disaggregation/utils.py#L409-L444)。请求不带 `bootstrap_host` 和 `bootstrap_room`，只生成一个 token，P 会[为这条请求跳过真实发送](https://github.com/sgl-project/sglang/blob/dd8b5932d58e054dd7e24fc98e12f1fc9101de36/python/sglang/srt/disaggregation/prefill.py#L633-L646)，再[把首 token 作为完整响应返回](https://github.com/sgl-project/sglang/blob/dd8b5932d58e054dd7e24fc98e12f1fc9101de36/python/sglang/srt/disaggregation/prefill.py#L1748-L1763)。服务仍使用 Mooncake 作为 PD 传输后端，HiCache 的 L3 读写也是真实的存储操作。

[本仓库较早的 `de7055f5`](https://github.com/AkiYangDev/sglang/blob/de7055f59645ebe03784b0980e1f222789f468a3/python/sglang/srt/managers/scheduler.py#L3002-L3018) 会拒绝缺少 bootstrap room 的 PD 请求。若 P 端预检导入 `answered_by_prefill` 失败，先核对分支。手填 room ID 不能代替 D 端握手。这种失败发生在正式测量之前，不能当成 TTFT 超标。

### 在两端启动

两台机器都准备好同一版脚本、权重和运行环境。下面按两端相同的示例目录写，实际目录可分别修改。P 和 D 都会生成各自的 `tent.json`，只有 P 生成 `mooncake.json`。P 上的 Master 仍然只服务本机 Store 客户端。PD 通信用两台机器互通的 IP，`PREFILL_IP` 两端都填 P 机地址。

**P 机，终端一**。如果同容器已有可复用的 Master，跳过这一步。

```bash
ROLE=prefill CACHE_LEVEL=3 MASTER_PORT=50051 bash start-legacy.sh master
```

**P 机，终端二**。服务默认监听本机 31420。根据实际大页规格设置 `MC_STORE_HUGEPAGE_SIZE`。

```bash
export ROLE=prefill CACHE_LEVEL=3 SERVER_PORT=31420
export BASE=/srv/sglang-legacy MODEL_PATH=/models/DeepSeek-V4.1-Flash-1017
export SGLANG_PATH="$BASE/checkout/python"
export MASTER_PORT=50051 SEGMENT_SIZE=2gb MC_STORE_HUGEPAGE_SIZE=2MB
read -r -p 'P 机通信网卡 IP > ' NODE_IP
read -r -p 'P 机通信网卡名 > ' PD_IF
export NODE_IP PD_IF PREFILL_IP="$NODE_IP"
bash start-legacy.sh --preflight && bash start-legacy.sh serve
```

**D 机**。这里用 31421 区分两个角色。D 启动 PD 传输引擎，不申请 P 端的 Store 内存段。脚本按框架默认的 Decode 路径关闭 D 端 Radix Cache。

```bash
export ROLE=decode SERVER_PORT=31421
export BASE=/srv/sglang-legacy MODEL_PATH=/models/DeepSeek-V4.1-Flash-1017
export SGLANG_PATH="$BASE/checkout/python"
read -r -p 'D 机通信网卡 IP > ' NODE_IP
read -r -p 'D 机通信网卡名 > ' PD_IF
read -r -p 'P 机通信网卡 IP > ' PREFILL_IP
export NODE_IP PD_IF PREFILL_IP
bash start-legacy.sh --preflight && bash start-legacy.sh serve
```

两个端口分别在各自机器的另一个终端检查。确认对应的 `/ready` 成功，并核对 `/server_info` 里的角色和卡组。这里用回环监听方便在本机测试，不能直接把这两个回环地址交给跨机 Router。

```bash
# D 机执行
curl -fsS http://127.0.0.1:31421/ready
curl -fsS http://127.0.0.1:31421/server_info | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k:d.get(k) for k in ("disaggregation_mode","tp_size","attn_dp_size","hicache_storage_backend")})'
```

```bash
# P 机执行，检查脚本会核对 P 角色、拓扑、页大小和 Mooncake 后端
set -o pipefail
curl -fsS http://127.0.0.1:31420/ready &&
python3 -u check-hicache.py --port 31420 --p90 | tee "p90-$(date +%Y%m%d-%H%M%S).log"
```

### 90% 是怎样构造和验收的？

本例用原生 `/generate` 和合成 token ID。输入长度固定为 131072，按 128 token 一页算，共 1024 页。90% 对应 921.6 页，单条请求无法恰好对齐。把 40 条分为两组，整批可以正好做到 90%。

| 批次 | 请求数 | 每条复用页数 | 每条预期命中 | 每条需新算 |
| --- | ---: | ---: | ---: | ---: |
| 前 3 批 | 24 | 922 | 118016 | 13056 |
| 后 2 批 | 16 | 921 | 117888 | 13184 |
| 合计 | 40 | | **4718592** | **524288** |

先给每个 DP rank 各发一条不同的 128K 底稿，8 条预置单独记录，不进正式均值。随后每个 rank 只复用自己的底稿，每条正式请求都在表中指定的边界换掉第一个后缀 token，后续内容也重新生成。这样上一条请求的后缀不会混入下一条的命中数。脚本逐条核对服务返回的 `cached_tokens`，再用 `Σ cached_tokens ÷ Σ prompt_tokens = 4718592 ÷ 5242880` 验收。

**本例用并发 8、正式请求 40 条**，每批 8 条同时放行，每个 DP rank 一条，上一批全部返回再发下一批，不额外限速。若验收指定了不同并发、请求数、到达速率或 AISBench 数据集，需要按指定条件重测。脚本把每条请求编码好后，在发出 HTTP 请求前开始计时。平均值取 40 条客户端首 token 延迟的算术平均，严格小于 7000 ms 才算达标。P95 取排序后第 38 条。生成 1 个 token 时 TPOT 和 ITL 没有计算区间。

### 90% 总命中里，有多少来自 L3？

先看自然命中的 `layer_tokens` 和 `storage_input_pct`。即使 `hit_pct=90`，如果全部来自 Device，结论也只能写“开着三级池化，90% 总命中”。要写成“90% 输入 token 从 L3 回读”，还得核对 `Σ storage ÷ 5242880`。L3 在全部命中里的占比用 `Σ storage ÷ Σ cached_tokens`，分母不同。

如果需要观察强制回读，**只在独占的空闲 P 测试实例上**单独运行下面这组。使用新的 seed，不复用前一轮热前缀。每批前等待备份计数增长，再清掉 P 实例的本地缓存，整个过程会清 5 次。任何一批没有写入证据就停止。这个过程会改变缓存状态，不与自然命中的 7 秒验收混算。

```bash
set -o pipefail
python3 -u check-hicache.py --port 31420 --p90 --flush-local | tee "p90-storage-$(date +%Y%m%d-%H%M%S).log"
```

**记录结果时保留原始日志。** 正式请求异常会停止本轮，不能只拿部分成功样本求平均。自然组的输出吞吐按正式 40 个输出 token 除以第一条正式请求发出到最后一条完成的墙钟时间计算，包含批间空隙。强制回读组只看分层计数和延迟，清缓存的等待不计入单条 TTFT。

| 记录项 | 自然命中，验收组 | 清本地缓存，诊断组 |
| --- | --- | --- |
| 配置 | 1P×8 卡 + 1D×8 卡，P 直连，C8，40 条正式 | 同左，另用新 seed |
| 输入 / 输出、完成数、失败数 | 待测 | 待测 |
| 实际总命中率、Device / Host / Storage tokens | 待测 | 待测 |
| 平均 / P95 TTFT、平均 E2E（ms） | 待测 | 待测 |
| 输出 tok/s、主机内存峰值 | 待测 | 仅另记内存峰值 |
| 判定 | 40/40，0 失败，逐条命中符合表格，平均 TTFT < 7 s | 每条均有 L3 命中再看实际 L3 占比 |

## 常见问题

**单机 8 卡要开几个 Master？会占用一张 NPU 吗？**

本例只开一个 Master，8 个 Worker 连接它。Master 做对象管理，不需要单独留一张推理卡。内存段由各个客户端提供。Master 活着不代表数据一定还在，重启所有提供内存的 Worker 后，不能假设原来的 KV 一定能恢复。

**同一个 Mooncake 能同时给 PD 和 HiCache 用吗？**

可以在同一套部署里使用。看两个参数就能区分用途。 `--disaggregation-transfer-backend mooncake` 用于 P 和 D 交接 KV，`--hicache-storage-backend mooncake` 让 HiCache 把可复用前缀存进 L3。只配前者没有启用 L3。本例为 Store 单独建传输引擎，也不把 PD 的 `31001` 当成 Master 的 `50051`。

**不同模型或不同量化版本能不能共享？**

可以共用基础设施，但复用同一份 KV 需要权重、前缀 token、KV 格式和切分方式兼容。遇到权重更新、不同存储布局或不兼容的部署，给 `extra_backend_tag` 换个值。这个字段只用于区分缓存键，不能当作租户权限控制。

**看到了报错，从哪里查？**

| 现象 | 先查什么 |
| --- | --- |
| 找不到 `mooncake.store` 或 `libmf_smem.so` | 在实际启动容器里检查 Python 环境、Mooncake 构建和动态库搜索路径。PD 两端都需要传输库，Store 包在 P 端也必须能导入。 |
| Master 连不上 | 核对同一网络命名空间的 `MASTER_PORT` 和进程监听。端口能连只说明 TCP 通，继续看每个 Worker 的 setup 和 warmup 日志。 |
| TENT 没走 URMA | 看实际运行目录的 `tent.json`、网卡 IP、`MF_STORE_PROTOCOL` 及日志中的 `data_op_type=device_urma`，核对设备内核是否匹配。 |
| 内存段申请失败 | 先确定失败在 L2 还是 Store。L2 查 Host 池和普通内存余量，L3 查大页规格与余量，分别调整 `HICACHE_RATIO` 或 `SEGMENT_SIZE`。 |
| 总命中高，`Storage=0` | 先看 Device、Host 是否已经命中。若清理本地后仍为 0，查写入增量、命名空间、前缀是否相同、对象是否已淘汰。 |
| `storage` 字段没返回 | 无缓存命中时整段 details 可能为空。检查服务的 `--enable-cache-report` 和客户端输出。使用 `sglang.benchmark.serving` 时另加 `--cache-report`。 |
| `/flush_cache` 被拒 | 核对是否还有运行或排队的请求、是否需要管理员鉴权。先保留现场，避免把忙碌或拒绝清理误判成回读失败。 |
| 命中率高，TTFT 反而长 | 固定请求与并发，先看实际新算 token 数，再区分排队、L3 预取和 Host → NPU 搬运耗时。`wait_complete` 会等待本次预取完成。对比时同时列平均值、P95 和各层命中数。 |

### 单机对照怎么记录

同一版本、同一权重和可见 8 卡，用相同输入、分词、并发、速率、预置方法和计时窗口。另存 `version.txt`、`launch.args`、服务日志及客户端原始记录。主机内存峰值按相同窗口另采，记录普通内存和大页，避免把共享映射按进程重复相加。下表是待填写的实测记录。

| 指标 | L1 | L2 | L3 |
| --- | --- | --- | --- |
| 成功 / 总请求数、失败数 | 待测 | 待测 | 待测 |
| Device / Host / Storage 命中 tokens | 待测 / — / — | 待测 / 待测 / — | 待测 / 待测 / 待测 |
| 平均及 P95 TTFT、平均 E2E（ms） | 待测 | 待测 | 待测 |
| 输入 / 输出吞吐（tok/s） | 待测 | 待测 | 待测 |
| 主机内存峰值（GiB） | 待测 | 待测 | 待测 |

## 完整启动脚本

保存为 `start-legacy.sh`。单机默认 `ROLE=single`、`CACHE_LEVEL=3`。想看某次到底传了哪些参数，直接查对应目录的 `launch.args`。

```bash
#!/usr/bin/env bash
set -eo pipefail

# 单机同容器。两个终端共用回环上的 Master，Worker 的 TENT 地址另填。
ROLE=${ROLE:-single}  # single 用单机服务，prefill 和 decode 分别起 P 和 D
case "$ROLE" in
  single|prefill) CACHE_LEVEL=${CACHE_LEVEL:-3} ;;
  decode) CACHE_LEVEL=1 ;;  # D 端不挂 HiCache，Radix 由框架的 Decode 规则关闭
  *) echo 'ROLE 只能填 single、prefill 或 decode' >&2; exit 2 ;;
esac
# 1 = Device，2 = Device + Host，3 = 再接 Mooncake
case "$CACHE_LEVEL" in
  1|2|3) ;;
  *) echo 'CACHE_LEVEL 只能填 1、2 或 3' >&2; exit 2 ;;
esac
MASTER_PORT=${MASTER_PORT:-50051}    # Master 的 RPC 端口，改动时两个终端保持一致
case "${1:-serve}" in
  master)
    [[ $CACHE_LEVEL == 3 ]] || { echo "只有 L3 需要 Master" >&2; exit 2; }
    exec mooncake_master --rpc_address=127.0.0.1 --rpc_port="$MASTER_PORT" ;;
  serve|--preflight) ;;
  *) echo "Usage: bash $0 {master|--preflight|serve}" >&2; exit 2 ;;
esac
BASE=${BASE:-/srv/sglang-legacy}
export SGLANG_PATH=${SGLANG_PATH:-"$BASE/checkout/python"}
export MODEL_PATH=${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [[ ! -r "$MODEL_PATH/config.json" ]]; then
  printf 'Model config missing at %s/config.json\n' "$MODEL_PATH" >&2
  exit 1
fi

cache_dir() {
  local path=$1
  if [[ ! -d $path || ! -w $path ]]; then
    path="$BASE/cache/$2"
    mkdir -p -- "$path" || return
  fi
  printf '%s\n' "$path"
}
CANNBOTDSL_CACHE_DIR=$(cache_dir "${CANNBOTDSL_CACHE_DIR:-$BASE/cache/cannbotdsl}" cannbotdsl)
CCACHE_DIR=$(cache_dir "${CCACHE_DIR:-$BASE/cache/ccache}" ccache)
CCACHE_TEMPDIR=$(cache_dir "${CCACHE_TEMPDIR:-$BASE/cache/ccache_tmp}" ccache_tmp)
export CANNBOTDSL_CACHE_DIR CCACHE_DIR CCACHE_TEMPDIR

if [ ! -f "$SGLANG_PATH/sglang/launch_server.py" ]; then
  printf 'SGLang release checkout missing at %s\n' "$SGLANG_PATH" >&2
  exit 1
fi
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh || exit 1
source /usr/local/Ascend/nnal/atb/set_env.sh || exit 1
SGL_KERNEL_NPU_PATH=${SGL_KERNEL_NPU_PATH:-}
if [[ -z $SGL_KERNEL_NPU_PATH && -r "$BASE/a5-operators/sgl_kernel_npu/__init__.py" ]]; then
  SGL_KERNEL_NPU_PATH="$BASE/a5-operators"
fi
export SGL_KERNEL_NPU_PATH
if [ -n "$SGL_KERNEL_NPU_PATH" ] && [ ! -f "$SGL_KERNEL_NPU_PATH/sgl_kernel_npu/__init__.py" ]; then
  printf 'Operator overlay is missing: %s\n' "$SGL_KERNEL_NPU_PATH" >&2
  exit 1
fi
export PYTHONPATH="$SGLANG_PATH${SGL_KERNEL_NPU_PATH:+:$SGL_KERNEL_NPU_PATH}${PYTHONPATH:+:$PYTHONPATH}"

unset https_proxy http_proxy all_proxy HTTPS_PROXY HTTP_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=${SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION:-0}

# ===== Ascend Environment =====
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AI_CPU}
export ACL_DEVICE_SYNC_TIMEOUT=60

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error

# single node: use loopback
export HCCL_SOCKET_IFNAME=lo
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-63410}
export GLOO_SOCKET_IFNAME=lo
if [[ $ROLE != single ]]; then
  : "${PD_IF:?请填本机可用的 HCCL 和 Gloo 通信网卡名}"
  : "${PREFILL_IP:?请填 P 节点的通信 IPv4 地址}"
  export GLOO_SOCKET_IFNAME="$PD_IF" HCCL_SOCKET_IFNAME="$PD_IF"
  export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true  # PD 的 Transfer Engine 选 Ascend
  export ASCEND_MF_TRANSFER_PROTOCOL=device_urma     # PD 数据传输协议
  export MF_HYBM_USE_VMM_SEGMENT=1                  # 昇腾 的 MemFabric 段使用 VMM
  export ASCEND_MF_STORE_URL="tcp://$PREFILL_IP:31001" # 两端一致，区别于 L3 Master RPC
fi

export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-0}
export INF_NAN_MODE_FORCE_DISABLE=1

export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max

export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1800

export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

# ===== DSPARK =====
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0

export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=${DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ:-1}
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-150}

export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=${SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT:-0}
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0

# Mirrorless seq_lens: avoid the per-step pageable D2H + StreamSynchronize
# bubble in the ascend (draft) attention backend. 昇腾 reference sets this to 0.
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0

export SGLANG_DSV4_GRAPH_MAX_SEQ=${CONTEXT_LENGTH:-139264}

# NPU: avoid the CUDA-only pynvml path in the DSPARK NVLink vocab gather
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0

# ===== Tunables =====
PORT=${SERVER_PORT:-31420}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
TP_SIZE=${TP_SIZE:-8}
# 保留原有 TP/Attention DP 和 Prefill 配置。
ATTN_DP_SIZE=${ATTN_DP_SIZE:-8}
MEM_FRACTION=${MEM_FRACTION:-0.87}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-32}
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-32768}
CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-131072}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-327680}
DEEPEP_MODE=${DEEPEP_MODE:-auto}
MOE_A2A_BACKEND=${MOE_A2A_BACKEND:-ascend_ops}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-dsv4}
TOKENIZER_WORKERS=${TOKENIZER_WORKERS:-1}
ENABLE_DP_LM_HEAD=${ENABLE_DP_LM_HEAD:-1}

PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-139264}
HICACHE_RATIO=${HICACHE_RATIO:-1.1}     # L2 Host 池相对 Device 池的容量比例
SEGMENT_SIZE=${SEGMENT_SIZE:-2gb}      # 分摊前的 Store 容量，按存储侧 TP × PP 分摊
LOG_DIR=${LOG_DIR:-"$BASE/log"}         # 每次启动单独保存配置和日志
mkdir -p -- "$LOG_DIR"
run_dir=$(mktemp -d "$(cd "$LOG_DIR" && pwd)/hicache-L$CACHE_LEVEL.XXXXXXXX")
echo "Run directory: $run_dir"

echo "ROLE=$ROLE CACHE_LEVEL=$CACHE_LEVEL"
printf 'role=%s mode=%s\n' "$ROLE" "$CACHE_LEVEL" >"$run_dir/version.txt"
git -C "$SGLANG_PATH" rev-parse HEAD >>"$run_dir/version.txt" 2>/dev/null || echo 'commit unavailable' >>"$run_dir/version.txt"
python3 -V >>"$run_dir/version.txt"
python3 -m pip list --disable-pip-version-check 2>/dev/null | grep -Ei '^(sglang|torch|sgl.kernel|mooncake|memfabric)' >>"$run_dir/version.txt" || true
if [[ $CACHE_LEVEL == 3 || $ROLE != single ]]; then
: "${NODE_IP:?请设置本容器内可用的本机通信 IPv4 地址}"
# 保证 Python 进程能加载 MemFabric 和 Mooncake 的动态库
mf_dir=$(python3 -c 'import importlib.util as u; print(next(iter(u.find_spec("memfabric_hybrid").submodule_search_locations)))')
mc_dir=$(python3 -c 'import importlib.util as u; print(next(iter(u.find_spec("mooncake").submodule_search_locations)))')
export LD_LIBRARY_PATH="$mf_dir/lib:$mc_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS  # 清掉旧环境中的传输覆盖项
export MC_USE_TENT=1                         # 让 Mooncake 用 TENT 选择传输实现
export MC_TENT_CONF="$run_dir/tent.json"     # TENT 读取这份配置，决定走哪条传输路径
export MF_PROTOCOL=device_urma               # 昇腾 的 MemFabric 默认传输协议
export MF_STORE_PROTOCOL=device_urma         # Store 单独指定 URMA，避免继承其他协议
export MF_TRANSFER_TIMEOUT=10000             # MemFabric 等待传输收尾的超时，单位 ms
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0    # 支持此开关的版本让 Store 单独建传输引擎
export MOONCAKE_LOCAL_HOSTNAME="$NODE_IP"    # 显式指定本机地址，避免继承 LOCAL_HOSTNAME
STORE_CONFIG=""
if [[ $CACHE_LEVEL == 3 ]]; then
export MC_STORE_USE_HUGEPAGE=1               # 为 Store 内存段使用预留大页
export MC_STORE_HUGEPAGE_SIZE=${MC_STORE_HUGEPAGE_SIZE:-2MB}  # 必须与宿主机预留规格一致
STORE_CONFIG="$run_dir/mooncake.json"        # SGLang 读取这份配置来初始化 Mooncake Store

fi
python3 - "$NODE_IP" "$MASTER_PORT" "$SEGMENT_SIZE" "$STORE_CONFIG" "$MC_TENT_CONF" <<'PY'
import ctypes, ipaddress, json, socket, sys
from pathlib import Path
ctypes.CDLL("libmf_smem.so")
if sys.argv[4]:
    from mooncake.store import MooncakeDistributedStore

ip, port, size, store_path, tent_path = sys.argv[1:]
addr = ipaddress.IPv4Address(ip)
if addr.is_loopback or addr.is_unspecified:
    raise SystemExit("NODE_IP 请填本机网卡 IPv4 地址")
with socket.socket() as probe:
    probe.bind((ip, 0))

store = {
    "master_server_address": f"127.0.0.1:{port}",  # 同容器的 Master，负责分配和管理对象
    "local_hostname": ip,                          # 当前 Worker 对外通告的地址
    "metadata_server": "P2PHANDSHAKE",             # 客户端直接握手交换传输元数据
    "protocol": "ascend",                          # Mooncake Store 的 Ascend 接口
    "global_segment_size": size,                   # 例如 2gb，按二进制单位解析
    "extra_backend_tag": "dsv41-legacy-tp8-dp8-v1",    # 缓存键前缀，换不兼容的权重或布局时也要换
}
tent = {
    "metadata_type": "p2p",                       # TENT 端使用点对点元数据交换
    "rpc_server_hostname": ip,                    # 传输引擎在本机使用的地址
    "rpc_server_port": 0,                         # 每个进程自行选一个空闲 RPC 端口
    "log_level": "info",                          # 在日志里核对初始化和实际协议
    "transports": {
        "memfabric": {"enable": True},            # 只启用 MemFabric
        **{name: {"enable": False} for name in (
            "ascend_direct", "rdma", "tcp", "shm", "gds", "hp_tcp", "fabric", "mnnvl", "nvlink"
        )},                                       # 禁用其他传输实现
    },
    "policy": [{
        "name": "default_memory",                 # 这条路由规则的名字
        "segment_type": "memory",                 # 规则匹配内存段
        "transports": ["memfabric"],              # 内存段的读写走 MemFabric
    }],
}
Path(tent_path).write_text(json.dumps(tent, indent=2), encoding="utf-8")
if store_path:
    Path(store_path).write_text(json.dumps(store, indent=2), encoding="utf-8")
    with socket.create_connection(("127.0.0.1", int(port)), timeout=3):
        print("Master RPC port reachable")
PY
fi

server_args=(
  --model-path "$MODEL_PATH"                                    # 权重和模型配置目录
  --served-model-name "$SERVED_MODEL_NAME"                      # API 接受的模型名
  --host 127.0.0.1 --port "$PORT"                               # 推理服务仅供本机访问，端口默认 31420
  --tp-size "$TP_SIZE" --pp-size "$PP_SIZE"                     # 模型 TP 默认 8，流水线 PP 默认 1
  --page-size 128                                               # KV 页粒度为 128 个 token
  --trust-remote-code                                           # 允许加载可信权重目录中的模型代码
  --device npu                                                  # 计算设备用 Ascend NPU
  --attention-backend "$ATTENTION_BACKEND"                      # 使用 DeepSeek V4 注意力实现
  --attn-dp-size "$ATTN_DP_SIZE"                                # Attention DP 默认 8，影响每组存储 TP
  --watchdog-timeout 9000                                       # 调度器 watchdog 超时，单位秒
  --max-running-requests "$MAX_RUNNING_REQUESTS"                # 同时运行的请求上限，默认 32
  --mem-fraction-static "$MEM_FRACTION"                         # 权重和静态 KV 池等占用的显存比例预算
  --max-prefill-tokens "$MAX_PREFILL_TOKENS"                    # Prefill 调度的 token 预算
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"                # 长输入分块大小，单位 token
  --context-length "$CONTEXT_LENGTH" --kv-cache-dtype auto      # 模型上下文上限，KV 数据类型由框架选择
  --reasoning-parser deepseek-v4                                # 解析 DeepSeek V4 的推理内容
  --language-model-only                                         # 只加载语言模型部分
  --moe-a2a-backend "$MOE_A2A_BACKEND"                          # MoE 通信后端，和 L3 后端分别配置
  --enable-metrics                                              # 开放 /metrics，供观察缓存写入等指标
  --enable-cache-report                                         # 响应中报告缓存命中来源
  --tokenizer-worker-num "$TOKENIZER_WORKERS"                   # 分词进程数量
)
if [[ $ROLE != single ]]; then
  server_args+=(
    --disaggregation-mode "$ROLE"                 # P 接收输入，D 执行后续解码
    --disaggregation-transfer-backend mooncake    # P/D 的 KV 传输后端
    --disaggregation-bootstrap-port 8998          # P 端 bootstrap 服务端口
    --load-balance-method round_robin             # 未显式指定 rank 的请求按轮询分配
  )
fi
if [[ $CACHE_LEVEL != 1 ]]; then
  server_args+=(
    --enable-hierarchical-cache                    # 打开分层缓存，启用 Host 层
    --hicache-ratio "$HICACHE_RATIO"               # 设置 L2 容量比例，不控制 L3 大小
    --hicache-io-backend kernel_ascend             # NPU 与 Host 之间用 Ascend 搬运内核
    --hicache-mem-layout page_first                # Host 侧按页组织 KV，方便整页读写
    --hicache-write-policy write_through           # 满足写入条件就向 Host 备份，不等 L1 淘汰
  )
fi
if [[ $CACHE_LEVEL == 3 ]]; then
  server_args+=(
    --hicache-storage-backend mooncake             # 挂接 L3，使用 Mooncake Store
    --hicache-storage-backend-extra-config "@$STORE_CONFIG"  # @ 后是 Store 的 JSON 文件路径
    --hicache-storage-prefetch-policy wait_complete # 等已发起的预取完成，可能拉长首 token 等待
  )
fi
case "$MOE_A2A_BACKEND" in
  # DeepEP 分支按 DEEPEP_MODE 选通信模式
  deepep) server_args+=(--deepep-mode "$DEEPEP_MODE") ;;
  # 默认 EP 与 TP 同大小，Prefill 用 alltoallv，Decode 用低时延通信
  ascend_ops)
    server_args+=(--ep-size "$TP_SIZE" --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}')
    ;;
  *) printf 'Unsupported MoE backend: %s\n' "$MOE_A2A_BACKEND" >&2; exit 2 ;;
esac
# LM Head 随 Attention DP 切分，CP 大于 1 时才开 Prefill 上下文并行
if [[ "$ENABLE_DP_LM_HEAD" == 1 ]]; then server_args+=(--enable-dp-lm-head); fi
if (( CP_SIZE > 1 )); then
  server_args+=(--enable-prefill-cp --attn-cp-size "$CP_SIZE" --cp-strategy "${CP_STRATEGY:-interleave}")
fi
# 这组默认关闭两阶段图和调度重叠，跳过服务端请求预热。Store 仍会做自己的读写预热。
if [[ ${DISABLE_GRAPHS:-1} == 1 ]]; then
  server_args+=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)
fi
if [[ ${DISABLE_OVERLAP_SCHEDULE:-1} == 1 ]]; then server_args+=(--disable-overlap-schedule); fi
if [[ ${SKIP_SERVER_WARMUP:-1} == 1 ]]; then server_args+=(--skip-server-warmup); fi
# 可选，权重加载后释放文件页缓存
if [[ ${WEIGHT_DROP_CACHE:-0} == 1 ]]; then server_args+=(--weight-loader-drop-cache-after-load); fi
# Device KV 的 token 上限，默认 327680。指定 SWA_FULL_TOKENS_RATIO 时调整滑窗与全局池配比。
if [[ -n ${MAX_TOTAL_TOKENS:-} ]]; then server_args+=(--max-total-tokens "$MAX_TOTAL_TOKENS"); fi
if [[ -n ${SWA_FULL_TOKENS_RATIO:-} ]]; then server_args+=(--swa-full-tokens-ratio "$SWA_FULL_TOKENS_RATIO"); fi
if [[ ${1:-serve} == --preflight ]]; then
  python3 - "$ROLE" "$CACHE_LEVEL" "${server_args[@]}" <<'PY'
import json, sys
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.server_args import prepare_server_args
role, level = sys.argv[1], int(sys.argv[2])
args = prepare_server_args(sys.argv[3:])
args.resolve_once()
a = resolving_view(args)
if role != "single" and (a.disaggregation_mode != role or a.disaggregation_transfer_backend != "mooncake"):
    raise SystemExit("PD 角色或传输后端不符")
if role == "prefill":
    from sglang.srt.disaggregation.utils import answered_by_prefill
    if (a.tp_size, a.attn_dp_size, a.pp_size, a.attn_cp_size) != (8, 8, 1, 1):
        raise SystemExit("128K/1 示例要求 P 端 TP8 / Attention DP8 / PP1 / CP1")
target = (level >= 2, role == "decode", "mooncake" if level == 3 else None)
actual = (a.enable_hierarchical_cache, a.disable_radix_cache, a.hicache_storage_backend)
if actual != target:
    raise SystemExit(f"缓存配置不符，预期 {target}，实际 {actual}")
keys = ("disaggregation_mode", "disaggregation_transfer_backend", "enable_hierarchical_cache", "disable_radix_cache", "tp_size", "attn_dp_size", "attn_cp_size", "pp_size", "hicache_storage_backend",
        "hicache_io_backend", "hicache_mem_layout", "hicache_ratio", "hicache_write_policy",
        "hicache_storage_prefetch_policy")
print(json.dumps({k: getattr(a, k) for k in keys}, indent=2))
if level == 3:
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStoreConfig
    extra, *_ = HybridCacheController.parse_storage_backend_extra_config(a.hicache_storage_backend_extra_config)
    cfg = MooncakeStoreConfig.load_from_extra_config(extra)
    if cfg.protocol != "ascend" or cfg.global_segment_size <= 0:
        raise SystemExit("检查 Store 的协议与容量")
    print("Master:", cfg.master_server_address, "protocol:", cfg.protocol,
          "global_segment_size (bytes):", cfg.global_segment_size)
PY
  exit 0
fi

printf '%q ' python3 -u -m sglang.launch_server "${server_args[@]}" >"$run_dir/launch.args"
echo "Service log: $run_dir/service.log"
exec python3 -u -m sglang.launch_server "${server_args[@]}" >"$run_dir/service.log" 2>&1
```

## 完整验证脚本

保存为 `check-hicache.py`。默认跑两条 32K 请求。`--p90` 跑上面的 128K/1 纯 P 场景。只有显式指定 `--flush-local` 才会清理本地缓存。

```python
#!/usr/bin/env python3
"""只访问本机的 SGLang 原生 HTTP 端点。默认不清缓存。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json
import math
import random
import secrets
import time
from urllib.request import Request, ProxyHandler, build_opener

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=31420)
p.add_argument("--rank", type=int, default=0)
p.add_argument("--p90", action="store_true", help="直连 Prefill 服务，128K/1，8 路并发")
p.add_argument("--seed", type=int)
p.add_argument("--flush-local", action="store_true",
               help="仅限独占的空闲 L3 测试实例。清掉整个实例的 L1/L2 后重放")
a = p.parse_args()
url = f"http://127.0.0.1:{a.port}"
http = build_opener(ProxyHandler({}))
NA = "NOT_OBSERVED"
seed = a.seed if a.seed is not None else secrets.randbits(48)
ids = random.Random(seed).choices(range(1000, 30000), k=32768)
print(f"seed={seed} p90={a.p90} flush_local={a.flush_local}", flush=True)

def counter():
    name = "sglang:backuped_tokens_total"
    with http.open(url + "/metrics", timeout=10) as r:
        values = []
        for line in r:
            fields = line.decode().strip().split()
            if not fields or fields[0].split("{")[0] != name:
                continue
            sample = line.decode().rsplit("}", 1)[-1].split()
            values.append(float(sample[0] if "{" in fields[0] else sample[1]))
    return sum(values) if values and all(map(math.isfinite, values)) else None

def generate(stage, ids=ids, target=a.rank, barrier=None):
    payload = {"input_ids": ids, "routed_dp_rank": target, "stream": True,
               "sampling_params": {"temperature": 0, "max_new_tokens": 1}}
    req = Request(url + "/generate", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    first, token, meta = None, None, {}
    if barrier:
        barrier.wait(timeout=60)
    start = time.perf_counter()
    with build_opener(ProxyHandler({})).open(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            meta.update(obj.get("meta_info") or {})
            out = obj.get("output_ids") or []
            if first is None and (out or meta.get("completion_tokens", 0) > 0):
                first = time.perf_counter()
            if token is None and out:
                token = out[0]
    end = time.perf_counter()
    if first is None or meta.get("completion_tokens") != 1 or meta.get("prompt_tokens") != len(ids):
        raise SystemExit(f"{stage} 请求未按 {len(ids)}/1 完成，请检查返回字段和服务日志")
    reason = meta.get("finish_reason")
    if isinstance(reason, dict) and reason.get("type") == "abort":
        raise SystemExit(f"{stage} 服务端中止了请求")
    rank = meta.get("dp_rank")
    if rank is not None and rank != target:
        raise SystemExit(f"实际 DP rank 为 {rank}，预期 {target}")
    details = meta.get("cached_tokens_details") or {}
    total = meta.get("cached_tokens")
    row = {k: details.get(k, NA) for k in ("device", "host", "storage", "storage_backend")}
    row.update(stage=stage, rank=rank if rank is not None else NA,
               cached_tokens=total if total is not None else NA,
               hit_pct=round(100 * total / len(ids), 2) if total is not None else NA,
               ttft_ms=1000 * (first - start), e2e_ms=1000 * (end - start),
               sent_rank=target, prompt=len(ids),
               first_id=token if token is not None else NA)
    print(json.dumps(row), flush=True)
    return dict(row, t0=start, t1=end)

def flush_after_backup(before):
    deadline = time.monotonic() + 60
    while True:
        now = counter()
        if now is None or now < before:
            raise SystemExit("写入计数缺失或重置，未清缓存")
        if now > before:
            print(f"backuped_tokens_total delta={now-before:g}")
            break
        if time.monotonic() >= deadline:
            raise SystemExit("60 秒内未观察到写入增量，未清缓存。检查备份日志或更换 seed")
        time.sleep(1)
    with http.open(Request(url + "/flush_cache?timeout=30", method="POST"), timeout=45) as r:
        if r.status != 200 or not r.read().strip().startswith(b"Cache flushed"):
            raise SystemExit("未确认本地缓存清理成功，停止重放")

def pure_p():
    with http.open(url + "/server_info", timeout=30) as r:
        info = json.load(r)
    expected = dict(disaggregation_mode="prefill", disaggregation_transfer_backend="mooncake",
                    enable_hierarchical_cache=True, hicache_storage_backend="mooncake",
                    tp_size=8, attn_dp_size=8, attn_cp_size=1, pp_size=1, page_size=128)
    for key, want in expected.items():
        if info.get(key) != want:
            raise SystemExit(f"核对 P 端 /server_info，{key}={info.get(key)}，预期 {want}")
    # 每个 rank 一条底稿。保留前 n 个 token，第 n+1 个必定不同。
    rng = random.Random(seed)
    base = [rng.choices(range(1000, 30000), k=131072) for _ in range(8)]
    def wave(label, prompts):
        gate = Barrier(8)
        with ThreadPoolExecutor(max_workers=8) as workers:
            jobs = [workers.submit(generate, label, seq, rank, gate)
                    for rank, seq in enumerate(prompts)]
            errors = [(i, str(job.exception())) for i, job in enumerate(jobs) if job.exception()]
            if errors:
                raise SystemExit(f"{label} 批失败 {len(errors)}/8，停止验收 {errors}")
            return [job.result() for job in jobs]

    before = counter() if a.flush_local else None
    if a.flush_local and before is None:
        raise SystemExit("未采到写入计数，不执行清理")
    warm = wave("prime", base)
    if any(x["cached_tokens"] != 0 for x in warm):
        raise SystemExit("预置请求已有命中或缺少计数，换新 seed 检查")
    rows, mismatches = [], 0
    for i, pages in enumerate((922, 922, 922, 921, 921)):
        n = pages * 128
        prompts = [prefix[:n] + [100 + i] + rng.choices(range(1000, 30000), k=131071-n)
                   for prefix in base]
        if a.flush_local:
            flush_after_backup(before)
            before = counter()
            if before is None:
                raise SystemExit("清理后写入计数不可用")
        batch = wave(f"measure-{i+1}", prompts)
        rows.extend(batch)
        mismatches += sum(r["cached_tokens"] != n for r in batch)
    def total(key):
        vals = [r[key] for r in rows]
        return sum(vals) if all(isinstance(x, int) for x in vals) else None
    if any(r["storage_backend"] not in (NA, None) and
           "mooncake" not in str(r["storage_backend"]).lower() for r in rows):
        raise SystemExit("运行时出现其他存储后端，停止验收")
    c = total("cached_tokens")
    times = sorted(x["ttft_ms"] for x in rows)
    avg = math.fsum(times) / len(times)
    layers = {k: total(k) for k in ("device", "host", "storage")}
    if any(x["rank"] == NA for x in rows):
        print("服务未逐条回传 dp_rank，仅能确认发送时指定的 rank")
    window = max(x["t1"] for x in rows) - min(x["t0"] for x in rows)
    ok = len(rows) == 40 and mismatches == 0 and avg < 7000
    print(json.dumps(dict(n=len(rows), failures=0, input_tokens=40*131072,
        cached_tokens=c, hit_pct=100*c/(40*131072) if c is not None else NA,
        layer_tokens={k:v if v is not None else NA for k,v in layers.items()},
        storage_input_pct=100*layers["storage"]/(40*131072) if layers["storage"] is not None else NA,
        ttft_avg_ms=avg, ttft_p95_ms=times[37], mismatches=mismatches,
        e2e_avg_ms=math.fsum(x["e2e_ms"] for x in rows)/40,
        output_tps=40/window if not a.flush_local else NA,
        input_tps=40*131072/window if not a.flush_local else NA,
        test="forced" if a.flush_local else "natural",
        target_met=ok if not a.flush_local else None)))
    if a.flush_local:
        if mismatches:
            raise SystemExit("重放命中数偏离 90% 配比")
        if not all(isinstance(x["storage"], int) and x["storage"] > 0 for x in rows):
            raise SystemExit("并非每条重放都有 L3 命中证据")
    elif not ok:
        raise SystemExit("命中数不符或平均 TTFT 未达标")

with http.open(url + "/ready", timeout=10) as r:
    r.read()
if a.p90:
    pure_p()
    raise SystemExit(0)
before = counter() if a.flush_local else None
if a.flush_local and before is None:
    raise SystemExit("未采到 L3 写入计数，未清缓存。检查 /metrics 和 --enable-metrics")
cold = generate("first")
hot = generate("repeat")
rows = [cold, hot]
if a.flush_local:
    if hot["storage_backend"] not in (NA, None) and "mooncake" not in str(hot["storage_backend"]).lower():
        raise SystemExit("当前后端不是 Mooncake，未清缓存")
    flush_after_backup(before)
    replay = generate("after_flush")
    rows.append(replay)
    if replay["storage"] in (None, NA):
        raise SystemExit("重放未返回 storage，无法确认 L3 命中")
    if replay["storage"] <= 0:
        raise SystemExit("重放的 storage 为 0，本次未命中 L3")
    print("L3 命中 token 数", replay["storage"])
    if replay["storage_backend"] in (NA, None):
        print("未返回后端名，请核对该次启动日志")
    elif "mooncake" not in str(replay["storage_backend"]).lower():
        raise SystemExit("L3 命中来自其他后端，请检查服务端口")
tokens = [r["first_id"] for r in rows]
if NA in tokens:
    print("首 token 一致性", NA)
elif len(set(tokens)) != 1:
    raise SystemExit(f"首 token 不一致，请检查精度和缓存键 {tokens}")
else:
    print("首 token 一致", tokens[0])
```

参数可对照 [SGLang 的 Ascend Mooncake 部署说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_best_practices.mdx#deployment-with-mooncake-on-ascend-npu)、[DeepSeek-V4.1-Flash 的 HiCache 示例](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx#hicache-with-mooncake-storage) 和 [Mooncake 的 MemFabric 配置说明](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/transport/memfabric_transport.html)。
