# 64 路单图请求为什么会慢下来

**如果先不改代码，普通 `HCCL_BUFFSIZE=32` 已有明显价值。** 原版首次 64 路从 691.22 提至 832.22 输出 token/s。对显存紧张的服务，再叠加 [Gate 补丁](gate.patch) 后，连续两轮均无分配警告，四卡最低采样余量从 50 提至 111 MiB。组合配置两轮共 128 条请求，按总输出除以总时间为 **862.53 输出 token/s**。这与此前 56 路 861.90 的水平接近。

环境沿用 [Issue #76](https://github.com/AkiYangDev/sglang/issues/76) 的 DeepSeek-V4.1-Flash-1214 四卡实验栈。每张 96 GiB Ascend 950DT 用 ACL 持有 12,288 MiB 至容器退出，模拟 84 GiB 可用容量。带宽、CPU 和互联仍来自原机。每张卡的实际预留见各组 `.hold`。

- 一轮同时提交 64 条流式请求，每条 1 张 640×384 合成纯色 PNG，模板和图片计入 4096 输入，固定生成 1024。温度 0，关闭 thinking、投机解码和多模态预处理缓存，每次生成独立缓存盐。无额外限速。首先运行 4 条同长度热身，另计。
- 使用同一台机器、同一组设备和权重。TP4、EP4、attention DP1，Engram 行和 scales 在主存。BS64 单档解码图，预填充分块 1024，KV 上限 335872，`--swa-prefix-tails 0`。CANN 9.3.0.P250 B221、torch 2.13.0、torch-npu 2.13.0.post1+dev20261216。
- 代码基于 [6266398bd1](https://github.com/sgl-project/sglang/commit/6266398bd1913f3165db3c004b47924e9cb2fcfd)（#59860、#62102、#62103），含 #76 的 Engram 卸载补丁与实验版 [tp.patch](../tp.patch)。下文“原版”均指该栈未改 Gate 的版本。独立提交的 [#62651](https://github.com/sgl-project/sglang/pull/62651) 与此 TP 补丁有差别。

## 实测

表内每行 64 条请求，全部完成，缓存命中为 0。吞吐为 65,536 个输出 token 除以整组墙钟时间，包含排队和预填充。TTFT 从发送到收到首个非空内容增量，TPOT 为首末内容增量的时间差除以 1023，E2E 到收到结束标记。中位数按请求统计。点击组名下载 64 条原始记录。

| 组别 · 轮次 | 输出 token/s | TTFT P50 / 最大 (s) | TPOT P50 (ms) | E2E P50 (s) | 整组 (s) | 至末次 EXTEND / 后续 (s) | 分配警告 | 最低采样余量 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A · 原版 · 1](base64/base64-n64.jsonl) | 691.22 | 27.49 / 69.28 | 65.78 | 94.79 | 94.81 | 64.39 / 30.42 | 429 | 64 |
| [B · Gate · 1](opt64/opt64-n64.jsonl) | 821.38 | 24.90 / 54.08 | 53.63 | 79.76 | 79.79 | 49.55 / 30.24 | 17 | 65 |
| [B · Gate · 2](opt64/opt64-n64b.jsonl) | 834.66 | 27.43 / 53.16 | 49.91 | 78.49 | 78.52 | 53.15 / 25.37 | 119 | 65 |
| [A′ · 回切原版 · 1](back64/back64-n64.jsonl) | 689.02 | 25.81 / 69.34 | 67.72 | 95.09 | 95.11 | 64.81 / 30.30 | 382 | 66 |
| [C · Gate + 通信配置 · 1](tuned64/tuned64-n64.jsonl) | 829.79 | 24.70 / 53.03 | 53.03 | 78.95 | 78.98 | 48.39 / 30.58 | 0 | 111 |
| [C · Gate + 通信配置 · 2](tuned64/tuned64-n64b.jsonl) | 897.96 | 24.81 / 48.19 | 47.06 | 72.96 | 72.98 | 48.18 / 24.80 | 0 | 111 |
| [D · 仅通信配置 · 1](config64/config64-n64.jsonl) | 832.22 | 25.02 / 53.09 | 52.49 | 78.72 | 78.75 | 48.58 / 30.17 | 1 | 52 |
| [D · 仅通信配置 · 2](config64/config64-n64b.jsonl) | 872.33 | 24.95 / 49.60 | 49.02 | 75.10 | 75.13 | 49.59 / 25.54 | 21 | 50 |

**回切原版的第二轮在预填充阶段 OOM，未纳入成功轮次的统计。** [原始异常栈](back64/back64.error) 指向 `engram.py:2109`，即 `(h * weight * key).sum(-1)` 为第二次乘法申请 80 MiB 的位置。这和从 profiling 推导出的临时张量大小一致。原版两次独立启动后的第一轮分别为 691.22 和 689.02 输出 token/s，两次都出现数百条分配警告。

- **只改变代码**。A、B、A′ 的启动脚本完全相同。B 首轮相对 A 提升 18.8%，最慢 TTFT 从 69.28 降到 54.08 秒。整组缩短 15.02 秒，其中到末次 EXTEND 标记的时间缩短 14.84 秒。B 连续两轮共 128 条请求均完成，合并吞吐 827.96 输出 token/s，仍分别记录到 17、119 条内存映射警告。
- **普通 HCCL 缓冲区**。C 在 B 上只把 `HCCL_BUFFSIZE` 从 64 调至 32。MoE 专用 `DEEPEP_HCCL_BUFFSIZE` 保持 272。解码图录制结束后，可用显存由 0.91 增至 0.98 GiB。C 两轮的最低采样余量均为 111 MiB，警告均为 0。显存仍紧，未验收长稳。
- **轮次差异**。C 两轮的最后一次 EXTEND 标记距起点为 48.39、48.18 秒，从该标记到最后一个客户端接收首字分别为 4.66、0.03 秒。B 也观察到 4.55、0.04 秒。暂时没有证据把这段首轮等待归因于某个 kernel 或编译。对照时优先比较各次启动的第一轮。
- **单独调配置的对照**。D 首轮 832.22，接近 C 的 829.79。D 的第二轮前另做了 8 条短请求，所以合并吞吐 851.80 与 C 的 862.53 仅作参考。D 两轮仍有 1 和 21 条分配警告，最低采样余量 52、50 MiB。用 32 缓冲区时，补丁最清楚的收益是显存余量。短测没有显示稳定的额外吞吐增益。

## 正确性检查的边界

四条 [短生成请求](parity.py) 都是 4096 输入、32 输出，单图和三图各两条。使用相同图片、温度 0，每次独立缓存盐，保存输出文本 SHA-256。B 和 C 四条一致。[D 首次](config64/parity.txt) 与 B、C 四条均不同，D 自身[紧接着重试](config64/detail.txt)也有三条改变，第二轮后的[第一组](config64/p2.txt)和[第二组](config64/p3.txt)同样有三条改变。各组此前的请求历史并不完全相同。无法依据这些结果判定文本差异的来源。

为隔离调度和历史状态差异，在单独的 [四卡 eager 服务](qa/qa.sh) 上运行 [双算检查](check_live.py)。同一前向、同一层、同一组真实输入下执行原版和补丁版 Gate，逐元素检查（`rtol=atol=0`），通过才记录形状并返回补丁版结果。扣除 [启动阶段](qa/qa.before) 每个 rank 的 16 次调用，四条请求每个 rank 新增 280 次，含 32 次 1024 行、248 次 4 行，合计 **1,120 次全部一致**。见 [rank 0](qa/verified0.tsv)、[rank 1](qa/verified1.tsv)、[rank 2](qa/verified2.tsv)、[rank 3](qa/verified3.tsv)。该诊断关闭解码图，未纳入性能测试。不能从这些样本推断整模在不同批次下完全确定。

另核对了 [主线 6af44a32](https://github.com/sgl-project/sglang/blob/6af44a321b9abc1199461f1805ef71d3927eb194/python/sglang/srt/layers/engram.py#L2193)，该函数和实验栈一致，单文件补丁能干净应用。没有在这个主线版本上重跑整模。

[上一轮 r64](../concurrency/r64/r64-n64.jsonl) 的分块为 512，64 路实测 523.06 输出 token/s。改为 1024 使预填充从 512 次减少到 256 次，但每次需要更大的临时张量。表中所有行固定 1024，所以不同分块之间的差额不算 Gate 收益。

## 从显存峰值定位到代码

1. [已有的内存 profiling](../boundary/memory84.zip) 记录了另一组短请求（b1，8 张图，3595 输入、4 输出）。从 0 卡数据库的第一条 TASK 起算，512.739 ms 处 OP_MEMORY 记录到 78,042.75 MiB 已分配显存。在这个时刻，两个 `aten::empty_strided`、一个 `aten::mul` 和一个 `aten::add` 分配的四块 80 MiB 空间同时存活。每块与 `1024 × 4 × 5120 × 4 B` 的 FP32 张量大小一致。这个 trace 只用来寻找候选，表中计时没有开启 profiler。
2. [Gate 补丁](gate.patch) 只改 PyTorch 回退路径。计算点积时让 `(h * weight).mul_(key)` 复用新乘积的内存。点积完成后释放局部引用，让 key 的 FP32 空间可用于后续广播。不会写入原始 x、kv 或权重。保留投影形状、运算顺序、归约维度、图像掩码和 CUDA 融合路径。
3. 将 token 行切成 512 行曾在 513 行的 BF16 测试中产生 224 个不同元素，最大绝对偏差 0.015625。已丢弃这个方案。
4. [单卡实测](gate.txt) 对照固定种子的 BF16 输入，8 种行数 × 有无图像掩码，全部通过 `rtol=0, atol=0`。1024 行带图像掩码时，Gate 增量峰值从 320.16 降至 240.16 MiB，设备事件中位耗时 0.6286 → 0.6089 ms。2048 行从 640.23 降至 480.23 MiB。各计时 20 次，先原版再补丁，计时仅作参考。CPU 侧另测 32 组，覆盖 FP32、BF16、空输入、旋转基、图像掩码，输出、梯度和输入不变性都通过。

每行的两段时间来自 [instrument.py](../boundary/instrument.py) 写出的 0 卡 `peak0.tsv`，以最后一次 EXTEND 返回后的主机时间戳分界。第一段包含已开始的解码和调度，第二段也含客户端收尾。它们不是设备 kernel 的独占耗时。四卡最低余量来自 EXTEND 和每 64 次前向的抽样，可能漏掉瞬时低点。分配警告按各轮起止时间筛选 `mapping failed with OOM` 日志行，不能换算成失败请求数或重试总耗时。

## 怎么复测

使用 [Issue #76 的环境和权重准备步骤](https://github.com/AkiYangDev/sglang/issues/76)。先在宿主机设置 `IMAGE`、`WEIGHTS`、`CPUS` 和 `MEMS`，导出为环境变量。把 `EVIDENCE` 指向本次证据提交的仓库根目录。每次选用一个全新准备的工作目录，其中包含 `python/sglang`、`ops.tgz`、`measure.py`、`hold.py`、`wrap.sh`、`sample.py`。确认卡 0–3 空闲。各组按顺序独立启动，等待上组完全释放。不要在已有服务目录运行。

```bash
# 从下表选择一个 TAG，例为 B
TAG=opt64
D="$EVIDENCE/fm84/optimization"
bash "$D/replay.sh" "$TAG"
```

| TAG | 执行内容 |
|---|---|
| `gate` | 单卡 [BF16 对照](verify.py)，只测 Gate，读取原文件中相同版本的函数作为参考。不启动整模，不做 84 GiB 预留。 |
| `base64` | [原版启动](base64/base64.sh)，4 路热身 + 1 轮 64 路。 |
| `opt64` | [B 启动](opt64/opt64.sh)，应用 [gate.patch](gate.patch)，4 路热身 + 2 轮 64 路，附加 CPU 对照。 |
| `back64` | [回切原版](back64/back64.sh)，4 路热身 + 2 轮 64 路。 |
| `tuned64` | [C 启动](tuned64/tuned64.sh)，Gate 补丁及 `HCCL_BUFFSIZE=32`，4 路热身 + 2 轮 64 路。 |
| `config64` | [D 启动](config64/config64.sh)，原版仅设 `HCCL_BUFFSIZE=32`，4 路热身 + 2 轮 64 路，中间和结束后分别做两组短文本检查。 |
| `qa` | [独立整模诊断](qa/qa.sh)，4 卡 eager，最多 4 路，KV 上限 8192，依次发出四条短请求，每次调用同时检查两个 Gate。 |

[完整入口](replay.sh) 校验源文件及补丁后的 SHA-256，加入监测、启动容器、等待 ready、压测、收集警告并释放自己启动的容器。容器启动沿用 [launch84.sh](../launch84.sh)，将 `DEEPEP_HCCL_BUFFSIZE` 设为 272。[bench.sh](../concurrency/bench.sh) 的主测试命令如下，入口已自动执行。所有组使用相同的 [客户端](../boundary/limits.py) 和 [流式计时](../../measure.py)。

```bash
bash bench.sh opt64 warm:one:4 n64:one:64 n64b:one:64
# 第一轮 64 路在容器内对应的请求命令
python3 -I -u limits.py test opt64-n64 one/64/4096/1024/3876
```

服务日志出现 `ready to roll`、`/v1/models` 可读、四卡各预留 12,288 MiB 后才会发请求。成功标志为每轮打印 `64/64`、4096 输入、1024 输出，服务端 `peak 64`。同一结果文件名不能重复使用。各组目录包括原始 JSONL、设备采样、启动与批次日志节选、分配警告，以及计时后运行的 [文本一致性检查](parity.py) 所生成的摘要（A 未做，A′ 在第二轮中止）。正式轮数少，未覆盖长稳、自然到达流量或真实共享前缀。

### 离线复算（Python 3.11 及以上）

```bash
cd "$EVIDENCE/fm84/optimization"
python3 ../concurrency/summary.py base64 opt64 back64 tuned64 config64
python3 steps.py */*-n*.jsonl
unzip -q ../boundary/memory84.zip 'card-0_ascend_pt/*/*.db' -d /tmp/mm76
python3 memory.py /tmp/mm76/card-0_ascend_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db
```

`gate.txt` 列顺序为行数、图像 token ID（None 代表不掩码）、两版峰值增量（MiB）、两版 NPU event 中位耗时（ms）。原始内存 DB 的 [MindStudio 截图](../boundary/memory.png) 对应 b1，未对 64 路正式轮次开 profiler。
