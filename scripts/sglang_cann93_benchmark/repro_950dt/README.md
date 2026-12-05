# 在 Ascend 950DT 上复现 DeepSeek-V4.1-Flash Prefill

在一台有 8 张 Ascend 950DT 的机器上，用同一套配置复现长上下文 Prefill。第一次换机，建议先跑 **8K**。这一档原机实测 **27,100.00 新算 tokens/s/NPU、302.29 ms/步**。预检通过后只跑一个档位，就能确认模型、算子、绑核和结果文件是否都正常。

每条请求输入 131,072 tokens（128K），其中前 126,976（124K）从已预热的缓存读取，末尾 4,096（4K）要新算。**8K 是每个 rank 单步可以处理的新算 token 数**，例如一个满步可以接下两条请求的 4K 后缀。换 chunk 时，每条请求的输入和缓存长度都一样。

## 1. 准备环境

在目标机器的 Linux aarch64 推理容器内执行。需要单机 8 张 UB 互联的 950DT、与宿主驱动匹配的 CANN 和 ATB，以及同一份 DeepSeek-V4.1-Flash-1017 checkpoint。优先使用已有的 CANN 9.3 推理镜像。

| 组件 | 原机实测版本 |
| --- | --- |
| CANN 和 Python | `9.3.0-beta.1`，CPython `3.12.15` |
| PyTorch | `torch 2.13.0+cpu`，`torch-npu 2.13.0` |
| Ascend Python 包 | `sgl-kernel-npu 2026.11.0.post4`，`cannbot-dsl 0.8.0`，`cann_shmem 1.7.0` |
| 编译环境 | C++20 host 编译器、Ninja、Python 开发头文件、DeepGEMM 构建依赖。原机设备 JIT 使用 GCC 11 标准库头文件 |

```bash
git clone --depth 1 --branch repro/dsv41-950dt-prefill-20261205 https://github.com/AkiYangDev/sglang.git
cd sglang
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
if [ -r /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi

# 改成当前容器里实际挂载的权重目录。
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
export PREP=scripts/sglang_cann93_benchmark/repro_950dt
test -r "$MODEL_PATH/config.json"
npu-smi info -t topo -i 0
taskset -pc $$
```

按拓扑表的 CPU Affinity 给每张卡选 12 个连续的本地核。八段按 `ASCEND_RT_VISIBLE_DEVICES` 的设备顺序排列，每段都要落在 `taskset -pc $$` 显示的进程可用范围内，且彼此不重叠。比如设备列表的第一个值是 `0`，CPU 布局的第一段就绑定给 NPU 0。以下是原机的布局示例，换机时按实测拓扑调整。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'
bash "$PREP/build_deps.sh"
```

`build_deps.sh` 在当前 Python/CANN 环境编译 DeepGEMM 和 MXFP8 扩展，并给 QLI 加上本次实测的 DMA seed 修复。常用的系统 GCC 11 头文件路径存在时，`run.sh` 会用它做 Bisheng 预检。自定义路径可通过 `BENCH_BISHENG_CCC_OVERRIDE` 传入。需要把依赖或结果放到持久盘时，可分别设置 `REPRO_DEPS`、`REPRO_WORK_DIR` 为绝对路径。构建产物要和目标机器的 Python、Torch、torch-npu、CANN 版本匹配。 [DeepGEMM 固定基线](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)

## 2. 先跑 8K，再跑全五档

以下命令都从仓库根目录、同一个已加载 CANN 环境的 shell 执行。

```bash
bash "$PREP/run.sh" --check 8192    # 解析生效参数和依赖，不启动八卡 Worker
bash "$PREP/run.sh" 8192            # 正式跑一档
bash "$PREP/run.sh"                 # 需要完整曲线时，再跑 2K、4K、8K、16K、32K
```

预检会核对两份 benchmark 文件、CPU 掩码和依赖来源。确认终端出现两个 SHA 校验 `OK`，以及 `[bisheng preflight] OK` 后再正式跑。如果出现头文件编译警告，先核对 `ASCEND_HOME_PATH` 是否指向实际 Toolkit、GCC 11 头文件是否可读。如果 QLI 校验不通过，先核对当前 Python 实际加载的 `sgl-kernel-npu` 版本，再运行依赖构建。

## 3. 看结果

正式运行开头会打印 `Results: <目录>`。以 8K 为例，打开该目录下的 `8192/`。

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
