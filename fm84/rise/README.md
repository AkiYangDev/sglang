# 四卡模拟 84 GiB · 64 路首次等待和 2048 分块实验

[Issue #76](https://github.com/AkiYangDev/sglang/issues/76) 的 DeepSeek-V4.1-Flash-1214，Ascend 950DT × 4，CANN 9.3.0.P250 B221。每卡实际 96 GiB，ACL 预留 12,288 MiB 直到容器退出，仅模拟可用容量。使用上轮 [实验栈和 Gate 补丁](../optimization/README.md)，TP4、EP4、attention DP1、Engram 行和 scales 主存卸载、ViT 融合。没有采用增加重复 FP32 转换的另一版 Gate。

**兼顾单图和三图，建议从 [gg40](gg40/gg40.sh) 开始。** 40 路、2048 分块、普通 HCCL 16、MoE 176，单图 3 轮 120 条合并 1,115.29 输出 token/s，三图 2 轮 80 条合并 1,122.38 输出 token/s。全部完成，最低采样余量 142 MiB，未见映射失败警告。44 路单图三轮合并 1,145.38，三图两轮合并 1,115.39。44 路只多了约 2.7% 的单图吞吐，三图的显存压力更大。

## 64 路首轮为什么多等了约 4.6 秒

单图 640×384 合成 PNG，每条包含图片和模板共 4096 输入，固定生成 1024，温度 0，thinking 和投机关闭，无共享缓存命中。每轮一次发出 64 条请求，无额外限速。两次启动都先热身 4 条同长度请求，再分别执行两轮。分块 1024，HCCL 32，MoE 专用缓冲 272，BS64 单档解码图，KV 上限 335872。与上轮相比，候选额外启用了 100 ms 主机栈采样。两次独立启动的编译缓存历史可能不同。

| 64 路 | 至末次 EXTEND 标记 (s) | 标记到最后首字 (s) | TTFT P50 / 最大 (s) | TPOT P50 (ms) | 整组 (s) | 输出 token/s |
|---|---:|---:|---:|---:|---:|---:|
| [原版首轮](../optimization/tuned64/tuned64-n64.jsonl) | 48.39 | 4.66 | 24.70 / 53.03 | 53.03 | 78.98 | 829.79 |
| [候选首轮](arg64/arg64-n64.jsonl) | 48.56 | 0.036 | 24.85 / 48.57 | 48.32 | 74.31 | 881.90 |
| [原版第二轮](../optimization/tuned64/tuned64-n64b.jsonl) | 48.18 | 0.03 | 24.81 / 48.19 | 47.06 | 72.98 | 897.96 |
| [候选第二轮](arg64/arg64-n64b.jsonl) | 48.46 | 0.032 | 24.95 / 48.46 | 47.10 | 73.16 | 895.76 |

**首轮吞吐提高 6.3%，第二轮低 0.25%。** 两轮合并由 862.53 到 888.78 输出 token/s。改动集中在第一次切换批量。没有证据表明稳定解码吞吐提升了 6.3%。候选的 [四条输出摘要](arg64/parity.txt) 与[上轮同请求历史的对照](../optimization/tuned64/parity.txt)相同；此前其他历史状态下的文本波动仍未解决。

### 怎么定位

1. [原版 36 路主线程采样](xl36/argmax-stacks.txt) 记录到 `sampler → row_argmax → Triton JIT → _run_vendor_npubin`。36 路实测间隔约 0.43 秒。此前 64 路仅有时间戳，未采到原版 64 路的调用栈。
2. 原版已经按行数启动 grid，又把行数传为 `tl.constexpr`。每个逻辑 program 只处理一行，重复的循环边界让批量变化触发额外编译。[候选](one_row.py) 直接使用 `tl.program_id(0)`，保留分块扫描、并列取最早位置和 NaN 处理。
3. [单卡对照](argcheck.txt) 按 1、4、36、40、48、49、56、64、65、72、96、128 行依次调用，词表宽 129280。64 行首次调用从 5013.63 ms 降到 0.11 ms，已编译后的事件中位耗时从 145.19 降到 65.91 µs。两个版本均与 CPU torch.argmax 一致，包含跨块并列、NaN、无穷值。首个 1 行用例还含进程初始化，不能用来比较。每行先原版后候选，单次切形状时间存在抖动。
4. [整模候选采样](arg64/argmax-stacks.txt) 仅在启动预热阶段采到该编译调用，正式 64 路首次等待缩至 0.036 秒。单算子、采样和整模数据共同支持形状特化是主要原因。

## 大分块能把吞吐推到哪里

一条请求的总输入仍然是 4096。分块从 1024 加到 2048 后，每条请求的 EXTEND 前向从 4 次减至 2 次。36 路单图首轮相邻标记的中位间隔 192.49 ms，64 路 1024 分块候选为 185.32 ms。分块变大后，单次间隔在这两组中接近。配置同时改变了并发、通信窗口和图规格，不能把差值全归于分块，更不能把整组吞吐当成视觉编码速度。

每条 1 张或 3 张 640×384 PNG。三图缩短文本填充，使总输入仍为 4096。每次启动使用与该组目标并发相同的单档解码图、最大运行请求数和 dispatch 上限。每轮请求数等于并发。下表中“原版”指 Argmax 原版，Gate 始终采用上轮补丁。

| 组别与完整启动命令 | 并发 | Argmax | 分块 | 总 token 上限 | 普通 / MoE 缓冲 |
|---|---:|---|---:|---:|---:|
| [xl36](xl36/xl36.sh) | 36 | 原版 | 2048 | 188928 | 32 / 160 |
| [xl40](xl40/xl40.sh) | 40 | 原版 | 2048 | 209920 | 32 / 176 |
| [gg40](gg40/gg40.sh) | 40 | 候选 | 2048 | 209920 | 16 / 176 |
| [gg44](gg44/gg44.sh) | 44 | 候选 | 2048 | 230912 | 16 / 192 |
| [arg64](arg64/arg64.sh) | 64 | 候选 | 1024 | 335872 | 32 / 272 |

以 n 开头的用例是单图，tri 是三图。每个链接包含该轮每条请求的原始记录。成功轮次均为 4096 输入、1024 输出、缓存命中 0、finish=length，所有解码采样均达到目标并发且使用图。分配警告是压测窗口内包含 `mapping failed with OOM` 的日志行数。

| 轮次 | 输出 token/s | TTFT P50 / 最大 (s) | TPOT P50 (ms) | E2E P50 (s) | 整组 (s) | 最低余量 (MiB) | 警告 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [xl36-n36](xl36/xl36-n36.jsonl) | 1050.06 | 7.36 / 14.31 | 27.11 | 35.09 | 35.11 | 252 | 0 |
| [xl36-n36b](xl36/xl36-n36b.jsonl) | 1076.38 | 7.07 / 13.39 | 26.55 | 34.23 | 34.25 | 252 | 0 |
| [xl36-n36c](xl36/xl36-n36c.jsonl) | 1063.08 | 7.09 / 13.38 | 26.95 | 34.66 | 34.68 | 252 | 0 |
| [xl40-n40](xl40/xl40-n40.jsonl) | 1034.96 | 9.46 / 17.94 | 29.42 | 39.56 | 39.58 | 52 | 33 |
| [gg40-n40](gg40/gg40-n40.jsonl) | 1102.01 | 8.26 / 15.52 | 28.24 | 37.15 | 37.17 | 168 | 0 |
| [gg40-n40b](gg40/gg40-n40b.jsonl) | 1121.31 | 7.74 / 14.73 | 28.12 | 36.51 | 36.53 | 168 | 0 |
| [gg40-n40c](gg40/gg40-n40c.jsonl) | 1122.79 | 7.73 / 14.68 | 28.09 | 36.46 | 36.48 | 165 | 0 |
| [gg40-tri40](gg40/gg40-tri40.jsonl) | 1134.78 | 8.20 / 15.48 | 27.25 | 36.08 | 36.10 | 142 | 0 |
| [gg40-tri40b](gg40/gg40-tri40b.jsonl) | 1110.26 | 8.14 / 15.42 | 28.09 | 36.88 | 36.89 | 144 | 0 |
| [gg44-n44](gg44/gg44-n44.jsonl) | 1133.99 | 9.07 / 17.21 | 29.96 | 39.71 | 39.73 | 52 | 0 |
| [gg44-n44b](gg44/gg44-n44b.jsonl) | 1151.69 | 8.78 / 16.74 | 29.64 | 39.10 | 39.12 | 50 | 0 |
| [gg44-n44c](gg44/gg44-n44c.jsonl) | 1150.64 | 8.59 / 16.59 | 29.87 | 39.14 | 39.16 | 50 | 0 |
| [gg44-tri44](gg44/gg44-tri44.jsonl) | 1073.94 | 11.22 / 19.62 | 30.03 | 41.94 | 41.95 | 66 | 43 |
| [gg44-tri44b](gg44/gg44-tri44b.jsonl) | 1160.17 | 9.20 / 17.39 | 28.95 | 38.82 | 38.84 | 88 | 0 |

**保留的失败和限制**

- [xl40 首次启动的第二轮](xl40/xl40.error) 在 Engram Gate 求平方时申请 160 MiB 失败。该轮中断，没有纳入成功轮吞吐。原版 40 路是本轮编译缓存从空目录开始后的首组，热身已出现警告。gg40 与其缓冲、采样算子和缓存历史不同，所以只能说明新条件下的实测表现。
- 44 路有一次启动时预留检查只观察到 12,287 MiB，程序立即退出，无测试结果。计入表格的重新启动在 [四卡预留记录](gg44/gg44.hold) 中均为 12,288 MiB。
- 44 路三图第一次有 43 条分配警告，第二次没有。44 路单图最低采样余量只有 50 MiB，属于容量探索。没有测试 45 路以上的 2048 分块，也没有认定物理上限。

## 怎么复现

在宿主机按 [Issue #76](https://github.com/AkiYangDev/sglang/issues/76) 第一步准备运行目录，导出同样的 `IMAGE`、`WEIGHTS`、`CPUS`、`MEMS`。将 `EVIDENCE` 设为包含此目录的证据仓库根目录。每个 TAG 用单独的干净运行目录，含 `python/sglang`、`ops.tgz`、`measure.py`、`hold.py`、`sample.py`、`wrap.sh`、`triton20.py`。确认目标 0–3 卡空闲。实验按 xl40、xl36、arg64、gg44、gg40 顺序使用同一工作区的编译缓存。新目录从冷缓存开始，首轮和显存余量可能有差别。

```bash
# 任选一组。xl40 是触发过 OOM 的失败复现。
TAG=xl36
D="$EVIDENCE/fm84/rise"
bash "$D/replay.sh" "$TAG"
```

[入口脚本](replay.sh) 校验并应用 Gate 补丁、添加 [显存计时](../boundary/instrument.py) 与 [主线程采样](observe.py)，复用 [容器启动脚本](../launch84.sh) 和 [压测脚本](../concurrency/bench.sh)。服务就绪且每卡持有 12,288 MiB 后才发请求，执行结束释放该容器。带 Argmax 改动的组仅覆盖容器临时 Python 副本。完整组内命令已由入口调用，例如 36 路为

```bash
bash bench.sh xl36 warm:one:4 n36:one:36 n36b:one:36 n36c:one:36
# 容器内的第一轮请求命令，单独运行时需要换新文件名
python3 -I -u limits.py test xl36-n36 one/36/4096/1024/3876
```

正式计时不启用设备 profiler。吞吐按整组输出 token 除以墙钟时间，包含排队和预填充。TTFT 从发送到首个非空文本，TPOT 按首末内容间隔除以 1023。EXTEND 分界是 0 卡主机标记，不能解释为设备独占时间。余量采样覆盖每次 EXTEND 和每 64 次前向，不能保证捕获瞬时最低值。只做短时并发摸高，未覆盖长稳、共享前缀和真实到达流量。

### 离线复算

```bash
cd "$EVIDENCE/fm84/rise"
python3 ../concurrency/summary.py xl36 xl40 arg64 gg44 gg40
python3 ../optimization/steps.py */*-n*.jsonl */*-tri*.jsonl
python3 results.py xl36 xl40 gg40 gg44 arg64
```

### 单独验证算子

在兼容的 NPU 容器内，从 `sgl-kernel-npu` 的 [a34fca04](https://github.com/sgl-project/sgl-kernel-npu/commit/a34fca040c37b4cf5c89aa2bac07b4a255000f79) 干净工作区运行。使用与 #76 匹配的 torch、torch-npu、Triton-Ascend 和已安装的算子包。测试前确保 Python 加载改动后的模块。实际验证使用镜像内算子包的临时副本，仅替换这个 Python 文件和导入官方测试目录。原文件与该提交内容相同。[两个文件的补丁](argmax.patch) · [6 项测试结果](pytest.txt) · [形状切换对照](argcheck.py)

```bash
set -euo pipefail
D="$EVIDENCE/fm84/rise"
P=python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/sample/row_argmax.py
TMP=$(mktemp -d)
cp "$P" "$TMP/row_argmax.py"
cp "$D"/{one_row,argcheck}.py "$TMP/"
git apply "$D/argmax.patch"
cmp "$P" "$TMP/one_row.py"
PKG=$(python3 -c 'import pathlib,sgl_kernel_npu; print(pathlib.Path(sgl_kernel_npu.__file__).parent)')
cp -a "$PKG" "$TMP/sgl_kernel_npu"
cp "$P" "$TMP/sgl_kernel_npu/implementation/triton/sample/row_argmax.py"
export PYTHONPATH="$TMP:${PYTHONPATH:-}"
python3 -m pytest tests/python/operators/sample/test_row_argmax.py --skip-acc-check=false --enable-perf=false -v -rs -x
TRITON_CACHE_DIR="$TMP/new-cache" python3 -Bu "$TMP/argcheck.py"
```

`argcheck.txt` 依次为行数、原版首次调用毫秒、原版热运行微秒、候选首次调用毫秒、候选热运行微秒。首次调用同步后按墙钟计时，热运行取 50 次 NPU event 中位数。
