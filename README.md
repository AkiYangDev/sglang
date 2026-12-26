# DeepSeek-V4.1-Flash-1214 · Ascend 950DT 视觉链路

本目录保存一次 TP1、单请求的对照。SGLang [#59860](https://github.com/sgl-project/sglang/pull/59860) 用同一套代码分别关闭和开启可选融合。vLLM Ascend 使用主线源码。两边从相同内存字节开始，计时到完整图像 embedding 在设备同步后可用。未启动语言模型或 HTTP 服务。

## 复算已发布数据

下载此目录后在目录中执行以下命令。只用 Python 标准库，无需 NPU 或模型。

```bash
python3 -m zipfile -e sg97.zip .
python3 -m zipfile -e vlnew.zip .
python3 summarize.py
```

- sg97 表示 SGLang 融合，native97 表示同一 PR 关闭融合，vlnew 表示 vLLM Ascend。rep 表示第二轮。各 JSON 文件的 raw 逐行记录处理器耗时、处理器返回至同步耗时和总耗时，单位 ms。每个场景每轮先预热 8 次，再计时 20 次。summary.json 合并两轮 40 次样本，P95 取第 38 个顺序统计量。runs 保留两轮各自的 P50。
- 两个 ZIP 均为 torch_npu 原始导出，内含 ascend_pytorch_profiler.db 与 trace_view.json。用 MindStudio Insight 打开 DB，在 Find 中搜索 sg97_single_1 或 vlnew_single_0 即可查看截图对应的请求。5 个场景每个采 3 次，与上面的无 profiling 样本分开。每个 *-profile.json 按请求列出 wall、busy、count 和 ops。busy 是请求内 COMPUTE_TASK_INFO 关联的 TASK 区间并集，按 globalTaskId 关联。ops 给出任务数及累计时间，单位 ms，任务可能重叠。
- cross-check.json 来自一次独立的输出复核，确认 vLLM 输出哈希与两轮一致后，用 CPU FP64 计算展平张量的余弦相似度。mae 和 max_abs 按 FP32 比较。六组计时数据省略了原始 FP32 余弦估计，原始延迟保留不变。没有使用输出相似度作为生成准确率。

## 运行版本与设置

| 组件 | 实测版本 |
| --- | --- |
| SGLang | [65a74c4129](https://github.com/sgl-project/sglang/commit/65a74c412905f47fe6c1d90d40abf9659889d422) |
| 视觉算子 | [fed157c291](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90) 的多模态 Python 与 Triton 文件 |
| vLLM Ascend | [cf929ec9bc](https://github.com/vllm-project/vllm-ascend/commit/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a) |
| vLLM | [60d790863c](https://github.com/vllm-project/vllm/commit/60d790863c710ca0b44a0630a876e14a30db8caf) |
| 共同环境 | Ascend 950DT 9572，CANN 9.3.0.P250 B221，PyTorch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216，Triton Ascend 3.6.0.post3，Python 3.12 |

两边共用基础环境，运行时加载指定源码。vLLM 使用源码快照，在环境中提供平台插件注册、A5 构建信息及本地开发版元数据，设置 VLLM_VERSION=0.0.dev0+g60d790863 以选择源码的非 0.35 分支。运行时确认 HAS_TRITON=True，使用 AscendMMEncoderAttention、AscendApplyRotaryEmb、AscendRMSNorm 和 AscendSiluAndMul。此处仅初始化视觉子模块，未跑官方镜像的整模服务。两边 CPU 亲和性为逻辑核 0–79，容器 CPU 配额 12 核。

## 重新测量

benchmark.py 为整理后的测试入口。准备装好以上版本与扩展的环境，SGLang 需要可用的多模态 Rust 扩展。MODEL_PATH 指向 [1214 官方权重](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214)，需要 config.json、tokenizer.json 和按索引可读取的视觉参数。本次只从分片提取 vision、aligner 与 image_ 开头的 266 个张量，相同内容共 970,536,960 字节。原模型索引 SHA256 为 defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e。

IMAGE_DIR 下需要 cat.jpeg、dog.jpeg、cat.png、odd.jpeg、large.jpeg、large.png、square.jpeg、wide.jpeg。样本按输入顺序记录 SHA256，可在 sg97.json 的 hashes 中核对。原图与模型未再分发，使用自备图片时结果会有差异。原图尺寸分别为 574×424、424×574、574×424、573×424、2400×1700、2400×1700、1050×1050、1792×896。RESULTS 使用新目录，避免覆盖已有数据。

```bash
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=8 TASK_QUEUE_ENABLE=1
export SGLANG_NPU_VIT_GRAPH_CAPACITY=0 VLLM_USE_V2_MODEL_RUNNER=1
export RESULTS="$PWD/results"
run_vision() {
  MODE="$1" TAG="$2" SGLANG_NPU_VIT_FUSION="$3" taskset -c 0-79 python3 benchmark.py
}
run_vision pr sg97 1
run_vision pr native97 0
run_vision vl vlnew 1
run_vision vl vlnewrep 1
run_vision pr native97rep 0
run_vision pr sg97rep 1
```

融合开关只影响 SGLang。用首轮写出的 vision_config.json 初始化 vLLM 的视觉配置。两套框架独立进程执行。原始测试在首轮 SGLang 与正式 vLLM 之间还做过依赖检查与预跑，未将这些数据纳入计时。两轮顺序相反，未做逐次交替。重新采集的 DB 位于各自 TAG 的 profiler 输出中，按上面的目录结构放置即可复算。
