# 在 Ascend 950DT 上复现 DeepSeek-V4.1-Flash Prefill

在一台有 8 张 Ascend 950DT 的机器上，用同一套配置复现长上下文 Prefill。第一次换机，按「[编译](BUILD.md) → 本机绑核 → 预检 → 正式 8K → 核验结果」的顺序走。原机 8K 实测 **27,100.00 新算 tokens/s/NPU、302.29 ms/步**，新机器上以相同计量口径核对实际结果。

每条请求输入 131,072 tokens（128K），其中前 126,976（124K）从已预热的缓存读取，末尾 4,096（4K）要新算。**8K 是每个 rank 单步可以处理的新算 token 数**，例如一个满步可以接下两条请求的 4K 后缀。换 chunk 时，每条请求的输入和缓存长度都一样。

## 脚本在哪里

以下路径都从 SGLang **仓库根目录**算起。克隆后进入 `sglang-950dt-repro`，执行 `git rev-parse --show-toplevel` 可以确认当前仓库的根目录。GitHub 上也可以直接点文件名查看。

| 做什么 | 文件 | 从仓库根目录执行 |
| --- | --- | --- |
| 第一次编译依赖 | [`build_deps.sh`](build_deps.sh) | `bash scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh` |
| 预检或正式跑 8K | [`run.sh`](run.sh) | `bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh 8192` |
| 采集 8K Profiling | [采集指南](PROFILING.md) | `bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --profile 8192` |
| 核验跑分结果 | [`verify_point.py`](verify_point.py) | `python3 scripts/sglang_cann93_benchmark/repro_950dt/verify_point.py "$RESULT_DIR/8192"` |

## 1. 准备环境

在目标机器的 Linux aarch64 推理容器内执行。需要单机 8 张 UB 互联的 950DT、与宿主驱动匹配的 CANN 和 ATB，以及同一份 DeepSeek-V4.1-Flash-1017 checkpoint。优先使用已有的 CANN 9.3 推理镜像。

[原机依赖版本和安装前自查](BUILD.md#参考环境与编译细节)

```bash
git clone --depth 1 --branch repro/dsv41-perf-1202-base https://github.com/AkiYangDev/sglang.git sglang-950dt-repro
cd sglang-950dt-repro
test -f scripts/sglang_cann93_benchmark/repro_950dt/run.sh
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
if [ -r /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi
```

### 编译依赖

从仓库根目录执行下面这一条。脚本会拉取固定源码、准备 QLI、编译两份扩展，再验证动态库可以加载。

```bash
bash scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh
```

看到 `DeepGEMM shared-input ABI and MXFP8 output extension loaded.` 就可以继续。遇到内网无法拉源码、需要手动指定编译器或想把产物放到其他目录，再打开 [编译指南](BUILD.md#参考环境与编译细节)。

### 设置权重和绑核

```bash
# 改成当前容器里实际挂载的权重目录。
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
test -r "$MODEL_PATH/config.json"
npu-smi info -t topo -i 0
taskset -pc $$
```

按拓扑表的 CPU Affinity 给每张卡选 12 个连续的本地核。八段按 `ASCEND_RT_VISIBLE_DEVICES` 的设备顺序排列，每段都要落在 `taskset -pc $$` 显示的进程可用范围内，且彼此不重叠。比如设备列表的第一个值是 `0`，CPU 布局的第一段就绑定给 NPU 0。以下是原机的布局示例，换机时按实测拓扑调整。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'
```

## 2. 先跑 8K，再跑全五档

在上面克隆的 `sglang-950dt-repro` 根目录执行。沿用已经加载 CANN、设置好 `MODEL_PATH` 和 `P8_CPU_LAYOUT` 的同一个 shell。编译时如果自定义了 `REPRO_DEPS`，这里也用同一路径。

脚本路径为 [`scripts/sglang_cann93_benchmark/repro_950dt/run.sh`](run.sh)。

```bash
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --check 8192    # 解析生效参数和依赖，不启动八卡 Worker
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh 8192            # 正式跑一档
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh                 # 需要完整曲线时，再跑 2K、4K、8K、16K、32K
```

预检会核对两份 benchmark 文件、CPU 掩码和依赖来源。确认两份 benchmark 均显示 SHA 校验 `OK`，同时出现 `[bisheng preflight] OK` 后再正式跑。预检核对了启动条件，正式执行与吞吐通过下一节的结果来判断。 [编译排错](BUILD.md#编译卡住时从哪里查)

需要看算子、通信或显存时间线时，按 [Profiling 采集指南](PROFILING.md) 单独跑一轮。指南列出了采集窗口、选卡和内存选项，以及文件路径和完成标记。

## 3. 看结果

正式运行开头会打印 `Results: <目录>`。把冒号后面的完整路径填给 `RESULT_DIR`。8K 的 `result.jsonl` 在该目录下面的 `8192/`，例如 `<Results 目录>/8192/result.jsonl`。继续从仓库根目录运行下面的核验命令。

```bash
# 将路径换成终端实际打印的 Results 目录。
export RESULT_DIR=/path/from/Results
python3 scripts/sglang_cann93_benchmark/repro_950dt/verify_point.py "$RESULT_DIR/8192"
```

核验命令读取实际缓存记录、逐卡完成事件和原生摘要。通过时会打印 **8 个 rank、1,024 条真实缓存请求、单卡吞吐和步时**。换机后先确认这些数据能复算，再比较吞吐。

| 文件 | 看什么 |
| --- | --- |
| `exit` | 脚本退出状态，`0` 表示这档执行结束且命令成功 |
| `result.jsonl` | `prefill_tokens_per_s_per_device` 是单卡新算吞吐，`prefill_avg_step_ms` 是平均步时。原机每档完成 1,024 条请求 |
| `terminal.log` | 搜索 `#cached-token` 和 `steady-prefill: NPU`，核对实际缓存接纳和逐卡 CPU 绑定 |
| `command.sh` | 本档调用原生 `benchmark.py` 的完整参数 |
| `raw/rank-*.json` | 八个 rank 的原始完成事件，用于复算计分窗口 |

下面是 2026-12-05 原机在同一套配置上的结果，可用于核对量级。平均步时是稳态 Prefill 步的耗时。每 rank 预热五个满步，再测十个满步，用十步的新算 token 数除以八卡中最慢的完成跨度。

| Chunk tokens/rank | 新算 tokens/s/NPU | 平均步时 |
| ---: | ---: | ---: |
| 2,048 | 17,481.38 | 117.15 ms |
| 4,096 | 25,804.46 | 158.73 ms |
| 8,192 | **27,100.00** | **302.29 ms** |
| 16,384 | 25,351.61 | 646.27 ms |
| 32,768 | 26,500.98 | 1,236.48 ms |

固定条件为 DP8/EP8/CP1、384+32 物理专家、开启 benchmark 强制轮转，每 rank 128 条请求。强制轮转让实验时的专家负载可控，生产请求的路由和吞吐随实际流量变化。原机通过了五档启动预检和性能复测，本候选的独立整模精度仍待复验。

[参考计分窗口](reference_results.json)保留了五档各八个 rank 的完成事件。时间以每个 rank 第 5 个满步完成为零点，最后一个事件是第 15 个满步完成。可直接用这些时间复算表中的步时和吞吐。

## 对应源码

`run.sh` 调用 randgun/sglang 的 `dsv41-perf-1202` 原生 benchmark。外层 `benchmark.py` 和实际运行、计时的 `steady_prefill.py` 都与 `991566b4c61c22ccf9b652e553be900aeda4960c` 逐字节一致。`_config.py` 增加了显式 Bisheng 头文件选项，模型运行路径和依赖包含原机跑分时的性能补丁。 [原始 benchmark 固定版本](https://github.com/randgun/sglang/tree/991566b4c61c22ccf9b652e553be900aeda4960c/scripts/sglang_cann93_benchmark)
