# 84 GiB 单图并发摸高 · 2026-12-30

**本轮最高整组吞吐为 [56 路](s56/s56-n56.jsonl)的 861.90 token/s。** 56 条请求全部完成，服务端 26 次解码采样均为 56 路，全部请求同时进入输出阶段后还有约 24.40 秒才出现第一条结束。最慢首字 42.09 秒，四卡最低采样余量 140 MiB。

**按 8 路步长，最高通过 72 路，80 路在预填充时 OOM。** [72 条请求](u72/u72-n72.jsonl)全部完成，[26 次解码采样](u72/u72-n72.events)均为 72 路，同时输出约 26.74 秒。不过相对 64 路，吞吐只从 523.06 增至 525.12 token/s，最慢首字从 100.20 增至 113.61 秒。[80 路](t80/t80.error)通过录图和四路热身，正式请求在预填充时因 0 卡显存分配失败而中止。没有测 73–79 路，也没有穷举配置。

沿用 #76 的 DeepSeek-V4.1-Flash-1214 四卡实验栈。每张物理 96 GiB 的 Ascend 950DT 持有 12,288 MiB，模拟 84 GiB。每条请求一张 640×384 PNG，图片和模板计入 4096，固定输出 1024。温度 0，关闭 thinking 和投机解码。每档一次性并发发出一整组请求，无额外限速。各档先核对服务端 usage，表内完整通过的请求均为零缓存命中，完成原因均为 `length`。

### 同样的请求，开多大的解码图

| 服务配置 | 请求并发 | 实际解码峰值 | TTFT 中位 / 最大 (s) | TPOT 中位 (ms) | 整组耗时 (s) | 输出 token/s | 最低余量 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| h16 | 4 | 4 | 2.05 / 2.99 | 15.38 | 17.78 | 230.39 | 598 |
| h16 | 8 | 8 | 3.54 / 6.36 | 17.99 | 21.95 | 373.18 | 599 |
| h16 | 12 | 12 | 5.00 / 9.26 | 20.30 | 25.77 | 476.77 | 579 |
| h16 | 16 | 16 | 6.56 / 12.36 | 21.86 | 28.93 | 566.31 | 579 |
| m32 | 16 | 16 | 6.38 / 11.65 | 23.60 | 30.53 | 536.70 | 510 |
| m32 | 24 | 24 | 9.24 / 17.81 | 27.60 | 37.48 | 655.68 | 490 |
| m32 | 32 | 32 | 12.37 / 24.03 | 31.38 | 44.49 | 736.52 | 470 |
| s56 | 32 | 32 | 12.66 / 24.09 | 32.96 | 46.39 | 706.31 | 182 |
| s56 | 48 | 48 | 18.29 / 35.85 | 40.06 | 59.29 | 829.04 | 160 |
| **s56** | **56** | **56** | **21.32 / 42.09** | **44.17** | **66.53** | **861.90** | **140** |
| r64 | 32 | 32 | 24.74 / 47.36 | 44.56 | 70.34 | 465.84 | 409 |
| r64 | 48 | 48 | 36.36 / 71.51 | 58.01 | 95.73 | 513.46 | 365 |
| r64 | 64 | 64 | 48.61 / 100.20 | 74.93 | 125.29 | 523.06 | 345 |
| u72 | 72 | 72 | 55.24 / 113.61 | 83.22 | 140.40 | 525.12 | 159 |

整组吞吐包含排队、预填充和解码。峰值来自 TP0 的 Decode batch，预填充排队时还未满并发。每个组合预热后测一组，不含长稳和正确性验收。显存余量取请求窗口内四卡最小采样值，可能漏掉瞬时低点。

- 若更看重首字和显存余量，建议从 **m32** 继续验证。s56 满载比 m32 满载多 17.0% 输出吞吐，最慢首字多等约 18 秒。
- 同为 48 路，s56 比 r64 的吞吐高 61.5%。每条请求的预填充分块从 8 块变为 4 块，最慢首字少等 35.66 秒。图大小、通信配置也有变化，这组对比无法单独量化分块的贡献。

### 运行参数和 BS64 的启动故障

每组的 `--max-running-requests`、`--cuda-graph-bs-decode`、`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` 取同一个值。上下文仍为 8192，page size 128。所有测试都保留 12 GiB 预留。配置表中最后两列为两个独立的环境变量。启动脚本内设置通用变量，专用变量在 Docker 启动参数中传入。m32 及后续轮次还在 Docker 命令中设置了 `-e ASCEND_PROCESS_LOG_PATH=/out/cannlog` 保存 CANN 日志。

| 组 | 图和并发上限 | 总 token 池 | 预填充分块 | swa-prefix-tails | HCCL_BUFFSIZE | DEEPEP_HCCL_BUFFSIZE |
|---|---:|---:|---:|---:|---:|---:|
| [h16](h16/h16.sh) | 16 | 86016 | 1024 | 默认 | 64 | 256 |
| [m32](m32/m32.sh) | 32 | 167936 | 1024 | 0 | 128 | 256 |
| [s56](s56/s56.sh) | 56 | 293888 | 1024 | 0 | 64 | 256 |
| [r64](r64/r64.sh) | 64 | 335872 | 512 | 0 | 64 | 272 |
| [u72](u72/u72.sh) | 72 | 377856 | 512 | 0 | 64 | 304 |
| [t80](t80/t80.sh) | 80 | 419840 | 512 | 0 | 64 | 336 |

独立缓存盐下没有前缀复用。通过 `--swa-prefix-tails 0` 去掉为复用前缀额外预留的空间，保留运行中请求的滑窗。真实共享前缀负载要另外验证命中率。

BS64 用 `DEEPEP_HCCL_BUFFSIZE=256` 时，通用 `HCCL_BUFFSIZE` 依次设 64、128、192 均在录图阶段报 `Get WinSize failed`。最后一次的 [CANN 日志](p64/p64.error)明确给出所需窗口 513.25 MB、实际 512.00 MB。[MoE 通信组选项](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/distributed/parallel_state.py#L141-L161) 优先读取专用变量。与第一次失败的配置相比，r64 将专用值从 256 调到 272，通用值保持 64，成功录图并完成 64 条请求。272 为通过实测的值，没有搜索最小值。

## 84 GiB 并发摸高的复现方法

使用 [Issue #76](https://github.com/AkiYangDev/sglang/issues/76) 的四卡实验栈，基线为 [6266398bd1](https://github.com/sgl-project/sglang/commit/6266398bd1913f3165db3c004b47924e9cb2fcfd)。保留实验版 `tp.patch`、Engram 权重及 scales 主存卸载、ViT 融合、TP4、EP4 和 attention DP1。后续独立的 [#62651](https://github.com/sgl-project/sglang/pull/62651) 与实验补丁有差异，不能把本次结果当作该 PR 的整模验收。

4 张物理 96 GiB Ascend 950DT 各用 ACL 持有 12,288 MiB，直至容器退出。每张卡的预留记录见各组 `.hold`。这一办法模拟可用容量，硬件带宽、CPU 和互联仍是原机规格。CANN 9.3.0.P250 B221，Python 3.12.16，torch 2.13.0，torch-npu 2.13.0.post1+dev20261216。

### 怎么复现

按 Issue #76 第一步准备工作目录并通过 `sha256sum -c tested.sha256`。在**包含本目录的证据提交**下使用以下命令，宿主机执行。每个配置使用单独的工作目录，确认目标 4 卡空闲且没有驱动命名空间占用。要求沿用第一步的 `WEIGHTS`、`IMAGE`、`CPUS`、`MEMS`。TAG 可换为表中其他组名。t80 是失败用例，会导致测试服务退出。每次只启动一组，运行前检查所选端口空闲。

```bash
# 在工作目录下，EVIDENCE 指向包含本目录的证据仓库根目录
set -euo pipefail
D="$EVIDENCE/fm84/concurrency"
TAG=m32
cp "$EVIDENCE"/fm84/boundary/{instrument,limits}.py .
cp "$D"/{bench.sh,analyze.py} .
cp "$D/$TAG/$TAG.sh" serve84.sh
python3 instrument.py
cp "$EVIDENCE/fm84/launch84.sh" launch84.sh
case "$TAG" in
  h16)
    cases=(warm:one:4 n4:one:4 n8:one:8 n12:one:12 n16:one:16)
    ;;
  m32)
    cases=(warm:one:4 n16:one:16 n24:one:24 n32:one:32)
    ;;
  s56)
    cases=(warm:one:4 n32:one:32 n48:one:48 n56:one:56)
    ;;
  r64)
    sed -i 's/DEEPEP_HCCL_BUFFSIZE=256/DEEPEP_HCCL_BUFFSIZE=272/' launch84.sh
    cases=(warm:one:4 n32:one:32 n48:one:48 n64:one:64)
    ;;
  u72)
    sed -i 's/DEEPEP_HCCL_BUFFSIZE=256/DEEPEP_HCCL_BUFFSIZE=304/' launch84.sh
    cases=(warm:one:4 n72:one:72)
    ;;
  t80)
    sed -i 's/DEEPEP_HCCL_BUFFSIZE=256/DEEPEP_HCCL_BUFFSIZE=336/' launch84.sh
    cases=(warm:one:4 n80:one:80)
    ;;
  *) exit 2 ;;
esac
if [[ "$TAG" != h16 ]]; then
  sed -i 's@-e HOLD_MIB=@-e ASCEND_PROCESS_LOG_PATH=/out/cannlog -e HOLD_MIB=@' launch84.sh
fi
bash launch84.sh "$TAG" > "$TAG.cid"
CID=$(cat "$TAG.cid")
release_container() {
  docker stop -t 12 "$CID" || true
  docker rm "$CID"
}
trap release_container EXIT
python3 sample.py "$TAG" > "gresults/$TAG.samples" &
bash bench.sh "$TAG" "${cases[@]}"
trap - EXIT
release_container
```

`bench.sh` 等待服务 ready、模型接口可读且每卡预留成功，随后复用 #76 的流式客户端。以 32 路为例，单组原始命令为 `docker exec -w /work "$CID" python3 -I -u limits.py test m32-n32 one/32/4096/1024/3876`。重复测试需换用新结果名，客户端以独占模式写文件。

### 怎么复算

在本目录执行 `python3 summary.py h16 m32 s56 r64 u72`，仅需 Python 标准库。每个目录保存实际服务脚本、预留量、服务日志摘录、TP0 调度、每次流式请求的耗时及 usage、4 个 rank 的显存采样。各配置先跑一次 4 路热身，`warm` 行不计入正式结果。不同轮次复用部分编译缓存，启动时间不计入吞吐。

- 每组同时提交 C 条单图请求，无外加速率限制。每条为独立 640×384 PNG，模板及图像计入 4096 输入，温度 0，关闭 thinking 和投机解码，忽略 EOS 强制生成 1024。逐条核对完成原因、输入输出和零缓存命中。该负载测试并发容量，不衡量回答质量。
- 整组输出吞吐 = 所有请求的实际输出 token 数之和 ÷ 从整组开始发送到最后一条流结束的时间。包含排队、图像处理、预填充和解码。TTFT 至首个非空正文，TPOT 为每条请求首末非空正文事件间隔 ÷ 1023，E2E 至流结束。P50 在组内取中位数。
- `peak` 为 TP0 解码日志中的最大实际运行数。`full/samples` 给出满并发采样次数和总采样次数。`overlap_s` 是最后一条收到首字到第一条结束的时间，不是逐步设备计时。预填充期间允许排队。
- `peak*.tsv` 依次为时间戳、forward 序号、模式、已分配、已保留、分配峰值、保留峰值、空闲、总量，内存字段单位为字节。非 decode 或每 64 次 forward 采一次，`free_MiB` 是请求窗口内跨卡最低采样值，可能漏掉瞬时低点。服务容器日志采用 UTC，宿主机为 UTC+8，毫秒级窗口按 Unix 时间戳对齐。
