# 八卡单机多模态服务对照

测量同一台 8 × Ascend 950DT 上的 OpenAI 兼容流式接口。执行方式为单机混部，注意力 DP8 × TP1、专家 EP8。每个请求由一个注意力组处理，包含模型输入处理、图像编码、语言模型预填充和逐 token 生成。这里没有把一张图切给八个注意力 rank。独立的[八卡视觉测试](../tp8/)采用另一种并行方式。

## 复算

在本目录执行 `python3 aggregate.py`。只需要标准库。它核对两边请求体的 SHA-256，筛选 `measure` 记录，重建 summary.json。每组一行，分别输出输入长度、输出长度、TTFT P50、TPOT P50、E2E P50、输出吞吐和失败数。

- 预先编码好包含 base64 图片的请求体。服务端与测试客户端在同一容器内，通过本机回环地址访问。计时从客户端发起 HTTP 请求开始，不含读取图片和制作请求体。
- TTFT 为收到第一个非空 content 片段的时间，跳过只含角色的事件。TPOT 为首末非空片段的间隔除以服务端报告的生成 token 数减一。按流式片段测量，服务端若合并多个 token 会影响结果。E2E 计至读到 [DONE] 并退出响应上下文。三者单位均为 ms。
- 每个并发槽收到响应即发下一条，无额外限速。并发 1 每组 20 条，并发 8 每组 32 条。吞吐按各组全部成功输出 token 数除以该组从发起到完成的墙钟时间，单位 token/s。失败记入窗口。P50 取中位数，P95 取从小到大第 ceil(0.95 × 样本数) 项。每组是一个连续窗口，未做多轮交叉统计。
- 各边在正式测试前跑八路预热和独立问答。每个正式窗口又分别预热 3 或 8 条。计时阶段 temperature=0，关闭思考、投机解码、前缀复用和计算图，固定生成 16 token。问答检查允许自然停止，最多生成 64 token。colors.py 每种排列测 3 次，无人工修正。
- 单图为猫，三图为猫、狗、猫，大图为 2400×1700 的猫，混合为大猫、竖版狗、宽版狗。全部为 JPEG。文件名与 SHA-256 见[单卡测试](../sg97.json)。合成颜色图在客户端内存生成。问答输出见 *-check.jsonl，颜色复测见 *-colors.jsonl。用于核对主要物体、顺序和格式，不计算通用准确率。

## 环境

| 项目 | SGLang | vLLM Ascend |
| --- | --- | --- |
| 框架 | [#59860 · 19f2e8b](https://github.com/sgl-project/sglang/commit/19f2e8bffbfeb39c14e8b1029cb619268281b2d3) | [插件 cf929ec](https://github.com/vllm-project/vllm-ascend/commit/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a) 与[插件指定](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/vllm-main-verified.commit)的 [vLLM a29e776](https://github.com/vllm-project/vllm/commit/a29e776ce1705c3976f375441aec6cb2afed8f1f) |
| 依赖 | [#1291 视觉代码](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)，启用融合 | nightly-main-a5 镜像内原生扩展，Python 源码按上行版本加载，另补 meteorjson 3.13.0 |
| CANN | 9.3.0.P250 B221 | 9.3.0.P036 B226 |
| PyTorch / torch_npu | 2.13.0+cpu / 2.13.0.post1+dev20261216 | 同左 |
| Engram | 分片驻留设备 | 主机共享表 |
| OpenMP / CPU | 4 线程，容器配额 240 核 | 10 线程，容器配额 240 核，自动绑核因容器内缺少 npu-smi 未成功 |
| 模型 | DeepSeek-V4.1-Flash-1214 原始 48 分片 | 同一目录，只读挂载 |
| 上下文与调度 | 上限 8192，每个 DP rank 分块 4096，最多 16 个请求 | 同左 |

SGLang 的分块和最大请求数按 DP 数量折算，启动参数为 32768 和 128。vLLM 每个 DP 副本直接设置 4096 和 16。SGLang 的 SGLANG_MM_FEATURE_CACHE_MB 控制特征传输池，独立的图像 embedding 缓存需设置 SGLANG_VLM_CACHE_SIZE_MB=0。vLLM 关闭前缀和处理器缓存后，[渲染器按请求和图片位置分配标识](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/renderers/base.py#L1123-L1142)。原始响应若未给出命中数，记录为 null。

## 在适配好依赖的环境中重跑

启动脚本记录模型与运行参数，不包含镜像构建。需要可用的 NPU、驱动、两边的原生扩展和匹配的 Python 环境。原 SGLang 环境通过预加载 libtorch_python 解决符号可见性问题。vLLM Ascend 使用 quay.io/ascend/vllm-ascend:nightly-main-a5，镜像摘要 sha256:e4e733514139581a875bc6faa62e0dc3c191cafe84d384c483e7440217fac518。使用源码目录时，VLLM_VERSION 负责选择开发版接口，避免从镜像自带 0.35.0 元数据误选发布版兼容分支。

将完整模型目录赋给 MODEL_PATH，确保容器内 /out 可写。将测试图片放入当前目录的 images 子目录，安装 aiohttp 和 Pillow。每次只启动一个服务，前一次完全退出并释放设备后再启动另一个。在第一个终端执行以下对应命令。SGLang 的管理密钥请通过本地安全方式注入启动和采集终端，不要提交到仓库。

```bash
bash launch-sg.sh
# 或者在另一轮使用 vLLM Ascend 环境
bash launch-vl.sh
```

第二个终端等 models 接口成功返回 dsv41，再执行对应测试。每轮用空目录存放结果。采集与计时分开，采集请求只生成 2 个 token。

```bash
curl -fsS http://127.0.0.1:30481/v1/models
tag=sg  # vLLM Ascend 使用 vl
for mode in warmup check bench profile; do
  python3 client.py "$tag" "$mode"
done
python3 colors.py "$tag" results
# 两边结果均已保存后执行
python3 aggregate.py results
```

## 时间线复查

两套服务分别在完成性能计时后启动 profiler，使用同一条单图请求，生成 2 token。每侧保留实际执行视觉编码的 DP 进程。sg-service.zip 中为 DP7，vl-service.zip 中为 DP1，含从 torch_npu 采集导出的 DB 和 trace_view.json。位置由调度器分配。用 MindStudio Insight 打开 DB，定位第 16 次 npu::npu_fused_infer_attention_score。*-vision.png 是 42 ms 窗口，*-wide.png 是 1700 ms 窗口。截图定位的 API 耗时和下述设备区间是两个量。

在本目录运行 `python3 vision_trace.py`，输出应与 vision-stats.json 一致。从 TASK 与 COMPUTE_TASK_INFO 按 globalTaskId 关联，取 32 次 FusedInferAttentionScore 中首个设备任务开始到最后一个结束的区间。统计与窗口相交的计算任务，截断到窗口内并合并重叠区间。uncovered_ms 为窗口时长减去计算覆盖时长，可包含同步、其他类型任务和等待，不能直接判为 CPU 瓶颈。此窗口略去第一层注意力之前和最后一层注意力之后的操作，不包含图像解码、整段视觉投影或完整语言模型。
