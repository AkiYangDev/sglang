# 复测 SGLang #49424

[实验记录](https://github.com/AkiYangDev/sglang/issues/46)使用上游 959cfe42c4a236c159d9342594d5e7b4e7bd36fe 和 DeepSeek-V4-Flash-0731 W8A8，内置 DSPARK。每种配置独立启动服务，每个负载开始前完整预热短请求，每轮清缓存后重新填充前缀。所有请求固定路由、贪心解码、忽略 EOS，客户端闭环并发，无限速。32K 和冷 128K 的请求体 SHA256 前 16 位分别为 c9a9c2c75d362f3f、2e5a09c4f0a77a54。

| 数据 | mixed | SGLANG_ENABLE_MIXED_PREFILL_SPEC_COORDINATION | SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION | 预算 |
|---|---|---|---|---|
| A1 | 关 | 0 | 0 | 原版 |
| C1 | 开 | 1 | 0 | 原版 |
| R1 | 开 | 1 | 0 | 保留 512 |
| D1 / D2 / D3 | 开 | 1 | 1 | 保留 512，仅冷 128K |

D1 启动时 freeze_gc 请求失败，D2 为独立重启后确认接口成功的复测。D2 的 DP0 混合计数在首轮才注册，客户端收完全部响应后严格检查报错。按首次注册从零累计可复算出 90 次混合验证和 90 次图执行。保留该轮原始时间，另在同一服务上重新预热，复跑两轮标为 D3，主表使用 D3。三个 D 组仅执行冷 128K 负载。A1、C1、R1 先跑 32K，再跑冷 128K，设备热态可能有差异。

保留 512 仅在 managers/schedule_policy.py 的 PrefillAdder 初始化中将 `self.rem_chunk_tokens -= num_mixed_decode_tokens` 改成 `pass`。只在本实验的分开前向路径测试。每组保持 TP8、Attention DP8、EP8、DeepEP auto、DP LM head、KV 上限 262144、页长 128、chunk 4096、context 135168、max running 128、DSPARK block 5 / 验证宽度 6、静态宽度、贪心草稿、主模型与草稿均显式 ModelSlim、Decode full 图、Prefill 图关闭、overlap 开启、图 batch size 1/2/4/6/8/12/16。环境为 Ascend 910C、CANN 9.2、torch_npu 2.13，使用兼容旧接口的 custom_ops。两种 HCCL 缓冲区环境变量均设为 1024 MB。

## 复核数字

```sh
python summarize.py
python step_times.py
python operator_counts.py
```

requests.csv 为无探针轮。时间以本批发起为零点，单位秒。gap 是相邻输出进度事件的间隔，不除以 token 增量。AR 是正确草稿数之和除以提议草稿数之和。输出仅保留哈希。steps.csv 为另起服务的 E1 原预算、F1 保留 512 各一轮。p、draft0/1、verify0/1、d、end 为相对本步起点的 NPU Event 毫秒时间戳，空白表示无对应标记。operators.csv 为单独预热采集的第 2153 步，从每卡 kernel_details.csv 只取四种 MoE 算子，起点为该卡首个 kernel，单位微秒。停止采集时有可能缺尾的提示，勿用其推断整个服务的耗时或纯通信等待。

## 重发同一批请求

用已按上表配置并启用 metrics 和 cache report 的专用服务。脚本会清空服务前缀缓存。Python 3.12 需安装 httpx 和 prometheus_client。下例为 mixed 组，A1 将 split 改为 off。所有 D 组只执行第二条。每次选用未存在的输出目录。

```sh
python workload.py --case 32 --target split --out run-32 --rounds 2
python workload.py --case cold128 --target split --out run-cold --rounds 2
```

workload.py 保留测试使用的请求构造、流式客户端和指标检查，合并了依赖脚本并简化了命令行。计数差值允许专用服务中新注册的标签。序列消失或计数倒退仍然报错。看到 round-0 和 round-1 均生成 round.json 表示两轮通过校验。脚本不会替你切换服务器开关。
