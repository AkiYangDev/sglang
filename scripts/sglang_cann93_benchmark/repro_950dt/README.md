# DeepSeek-V4.1-Flash · Ascend 950DT 纯 Prefill 五档复现

本分支保留 2026-12-05 跑五档时的 SGLang 源码、运行开关、专家布局和依赖补丁。五档使用同一套配置。各档原生计分结果为 **17,481.38 / 25,804.46 / 27,100.00 / 25,351.61 / 26,500.98** 新算 tokens/s/NPU，对应 2K、4K、8K、16K、32K chunk。候选配置已做性能复测，独立整模精度仍待复验。

## 用的是哪个 benchmark

入口是 randgun/sglang 的 `dsv41-perf-1202`，固定基线 `991566b4c61c22ccf9b652e553be900aeda4960c`。外层 `scripts/sglang_cann93_benchmark/benchmark.py` 和执行计时的 `python/sglang/benchmark/steady_prefill.py` 与该提交逐字节相同。启动时会校验这两份文件的 SHA-256。同行的 `_config.py` 增加了显式 Bisheng C++ 头文件选项，模型代码和依赖则包含跑分时的性能补丁。 [randgun benchmark 固定版本](https://github.com/randgun/sglang/tree/991566b4c61c22ccf9b652e553be900aeda4960c/scripts/sglang_cann93_benchmark)

## 1. 准备另一台机器

使用单机 8 张 UB 互联的 Ascend 950DT、Linux aarch64 和与宿主驱动匹配的 CANN 容器。参考环境为 CANN `9.3.0-beta.1`、CPython `3.12.15`、`torch 2.13.0+cpu`、`torch-npu 2.13.0`、`sgl-kernel-npu 2026.11.0.post4`、`cannbot-dsl 0.8.0`、`cann_shmem 1.7.0`。还需容器里的 ATB、DeepGEMM 构建依赖、C++20 编译器、Ninja 和 Ninja 所用的 Python 开发头文件。请复用目标机器上已有的 CANN 9.3 推理环境，在该 Python 环境中安装所需的 Ascend 组件。模型使用同一份 DeepSeek-V4.1-Flash-1017 checkpoint。

```bash
git clone --depth 1 --branch repro/dsv41-950dt-prefill-20261205 https://github.com/AkiYangDev/sglang.git
cd sglang
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
if [ -r /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi

export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
npu-smi info -t topo -i 0
taskset -pc $$
```

按拓扑输出为每张卡选 12 个连续的本地 CPU。掩码按 `ASCEND_RT_VISIBLE_DEVICES` 中的设备顺序排列，必须在容器的 cpuset 里且互不重叠。以下只演示参考机的布局，换机请填实际值。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'
export PREP=scripts/sglang_cann93_benchmark/repro_950dt

# 当前 CANN 容器已有可用的 C++20 Host 编译器时，可沿用其 CC/CXX。
bash "$PREP/build_deps.sh"
```

构建脚本固定 [DeepGEMM-Ascend 基线](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) 并应用实际跑分补丁，其中包括共享专家独立量化输入、MegaGate 和低延迟尾块所需的接口。它还在独立目录装配 QLI DMA seed 修复，并用当前 Torch/CANN 编译 MXFP8 投影输出扩展。DeepGEMM 设备 JIT 在参考机使用 GCC 11 标准库头文件，`run.sh` 在常见系统路径存在时自动设置。若所在容器的头文件路径不同，可设置 `BENCH_BISHENG_CCC_OVERRIDE`。依赖与缓存应保留在同一机器的持久目录，可用 `REPRO_DEPS` 和 `REPRO_WORK_DIR` 指定。构建后的 `.so` 需要匹配目标 Python、Torch、torch-npu 和 CANN。

## 2. 预检并跑 benchmark

```bash
bash "$PREP/run.sh" --check
bash "$PREP/run.sh"                # 跑全五档
bash "$PREP/run.sh" 8192           # 只复现 8K
```

预检使用原生 `--check`，打印实际生效的子进程命令而不开八卡 Worker。正式运行会打印结果根目录。每档的 `command.sh` 保存传给原生 benchmark 的完整参数，`result.jsonl` 保存摘要，`terminal.log` 保存缓存与绑核证据，`raw/rank-*.json` 保存逐卡完成事件。

实际输入长 131,072 tokens，其中 126,976 来自已预热的真实缓存，4,096 需要新算。DP8/EP8/CP1，384+32 物理专家，开启 benchmark 强制轮转，每 rank 128 条，五步预热、十个满步计分。表中吞吐是计分窗新算 tokens 除以最慢 rank 的完成跨度。强制轮转是可控对照条件，生产流量的专家负载和吞吐取决于实际路由。
