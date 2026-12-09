# 950DT 四机 Decode 对照

本分支直接基于 [BourneSun0527/sglang1 的 1209 提交](https://github.com/BourneSun0527/sglang1/commit/bab9e597ddb8eae5086a67660032222138b72be6)。已包含 [#177 的最终提交](https://github.com/randgun/sglang/pull/177/commits/bb5f78d9fe81eb701a39140ae5d3638725ee7ca2) 和 [#180 的最终提交](https://github.com/randgun/sglang/pull/180/commits/fd79ecfef08adb6f2114ffa61e971ef93b0d6f09)，检出后直接使用。

- **#177 Target**：脚本开启图外 Verify、Target metadata glue 和提前准备。符合静态 DSpark 条件时，启动日志会有 `Target verify metadata staged on a side stream beside the draft graph`。首次抓图要先刷新 Index-K 页表。
- **#180 Draft**：脚本开启 Draft metadata glue 和 ring commit/inject。纯 528B SWA 适用时，物理槽刷新同时产出写槽、KV 长度及可选 cycle bank。ring commit/inject 有自己的分派条件，应以目标 workload 的 trace 验证。

工作负载沿用 BourneSun0527/sglang1 的 1209 分支：每机 8 卡，TP/DP/EP32，128K 输入、4K 后缀，DSpark3、静态 Verify 宽度 4，CPU Engram，32 个冗余专家，开启轮转路由模拟及 encoder SWA bounded replay。轮转路由用于性能研究，生产模型的接受率须另外测量。

在四台机器上使用相同提交、权重和 CANN/torch_npu、DeepGEMM、DeepSelect、FlashMLA 依赖。沿用本机原有的 CANN 初始化、外部算子路径和集合通信网卡设置。脚本把当前检出的 SGLang 放在 PYTHONPATH 首位。RESULT_ROOT 必须是四台可读写的同一共享目录。

每台执行下列命令，将节点序号、主节点地址、权重、结果路径和绑核列表换成本机实际值。每轮实验使用相同的 RUN_ID 和模式，四台同时启动。绑核列表按本机 NPU 0 到 7 顺序填写八组核。

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash
export RESULT_ROOT=/path/to/shared/decode-results
export MASTER_ADDR='rank0-address'
export NODE_RANK=0  # 四台依次取 0、1、2、3
export P8_CPU_LAYOUT='<cpu-set0>;<cpu-set1>;<cpu-set2>;<cpu-set3>;<cpu-set4>;<cpu-set5>;<cpu-set6>;<cpu-set7>'
export RUN_ID=ep32-bs8-round1
bash scripts/sglang_cann93_benchmark/run_ep32_decode.sh 8 c1-on
```

| 模式 | C1 DeepGEMM / DeepSelect | C1 按页候选 | C2 DeepGEMM |
|---|---|---|---|
| c1-on | 开 | 开 | 开 |
| c1-score | 开 | 关 | 开 |
| c1-off | 关 | 关 | 开 |

用相同 BS 测三种模式。模式分别建目录，同一模式重跑要换 RUN_ID。默认 50 步预热、60 步正式窗，测速关闭 profiler。选好配置后换 RUN_ID，设 PROFILE_STEPS=5 再采 DP0。程序核对首次同步前已完成的迭代，若与正式窗重叠会报错。保留依赖版本、模型、绑核、路由设置和采样方式，按实际部署的 BS 各自选最快的配置。

result.json 中 steady_step_ms 按最慢 rank 的正式窗时长计算。steady_actual_output_tps 是全机实发 token 总数除以该时长。steady_accepted_drafts、steady_actual_proposals 是正式窗的接受数和实测提议数；无法观测分母时 steady_strict_ar 为 null。plot_tokens_per_s_per_device 沿用 DeepInfer 作图口径，按 75% 假定接受率换算。各 rank 的计时在本地相减，允许四个主机时钟有固定偏移。

检查四台日志中的 C2 Decode/Verify indexer using DeepGEMM and DeepSelect。c1-on 还应看到 C1 Decode/Verify indexer using DeepGEMM and DeepSelect 和 C1 candidate source using paged DeepGEMM and DeepSelect。若出现 retaining QLI/QSLI，先核对 worker 实际加载的算子包。Target 的图外 Verify 在首次抓图时刷新 Index-K 页表；纯 528B SWA Draft 在同一个物理槽 kernel 写读槽、写槽、KV 长度及可选 cycle bank。DP0 trace 可看 _build_draft_swa_slots、C1 restore 和 paged MQA。

这套脚本保留 CPU Engram offload 预取；设备驻留的八卡列交换不适用。网络接口与机房地址均由部署环境提供。脚本只启动本轮 benchmark。

## 单机八卡验证（2026-12-09）

以下结果取自同一台 8×950DT 的原生 steady-decode。TP8/DP8/EP8、BS8/rank、输入 131072、真实缓存前缀 126976、后缀 4096，每轮 64 个请求，50 步预热后取 60 个共同的满批步。使用 GPU/NPU 驻留 Engram、真实路由、0 冗余专家，未模拟接受率。四机脚本使用 CPU Engram、轮转路由、32 冗余专家，EP32 应用相同方法单独选配置。

| 配置 | 步时 ms | 实发 tokens/s（八卡合计） | AL（含 bonus） | 实际接受 / 提议 |
|---|---:|---:|---:|---:|
| c1-off | 15.940 | 14,904.79 | 3.712 | 10,415 / 11,520 |
| c1-score | 15.672 | 15,249.45 | 3.734 | 10,499 / 11,520 |
| c1-on | 15.973 | 14,698.54 | 3.668 | 10,247 / 11,520 |
| c1-score（独立复核） | 15.895 | 14,648.59 | 3.638 | 10,130 / 11,520 |

前三行在关闭 profiler 的条件下各跑一轮，按实发吞吐排序，本机优先 c1-score。相对 c1-off，实发吞吐增加 2.31%，步时缩短 1.68%。严格接受率也有波动，数字包含两方面影响。复核轮正式窗末步为 273，profiler 首次同步前最近完成步为 277，随后采了三步。两项回归覆盖首次抓图页表和纯 528B Draft 物理槽回放，pytest 输出为 `5 passed, 20 warnings in 10.37s`。
