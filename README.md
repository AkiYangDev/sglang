# DS1214 在 Ascend 950DT 上的视觉路径对照

配套 [sgl-project/sglang#59860](https://github.com/sgl-project/sglang/pull/59860)。每次请求从内存中的 JPEG 字节开始，结束于所有图片的完整 embedding 就绪。这里运行的是视觉子模型，不需要启动 HTTP 服务。

## MindStudio Insight 原始 profiling 下载

[Level 1 复测，11 组，22.91 MiB](profiles/DS1214-Level1.zip?raw=true) · [Level 0 首轮，7 组，5.68 MiB](profiles/DS1214-Level0.zip?raw=true) · [压缩包 SHA-256](profiles/SHA256SUMS.txt) · [三方测量与原图](https://github.com/AkiYangDev/sglang/issues/41)

要复核 Issue 的六张原图，请下载 Level 1。两个压缩包分别解压。打开 MindStudio Insight，点击 **Data Manager → Import Data**，选择某个配置下以 `_ascend_pt` 结尾的目录。例如先导入 `pr59860/vision_…_ascend_pt`。每个目录包含原始 `profiler_info.json` 以及 `ASCEND_PROFILER_OUTPUT` 下的 `ascend_pytorch_profiler.db` 和 `kernel_details.csv`。这三类文件保持设备端导出时的内容，未包含额外的采集缓存、训练数据或权重。

| 对照 | Level 1 | Level 0 |
|---|---|---|
| SGLang 父提交 | original | sg0 |
| #59860 完整 eager | pr59860 | sg1 |
| vLLM Ascend | vllm | vl1 |
| PR，Rust 预处理、原生 ViT | plain | sg2 |
| PR，NPU 预处理、原生 ViT | prep | sg3 |
| PR，Rust 预处理、融合 ViT | fused | sg4 |
| PR，图回放 | graph | sg5 |
| 禁用打包、单独回退残差与 RMSNorm、SiLU 或 RoPE | serial、nonorm、nogate、norotary | 未采集 |

在 **Timeline** 搜索 `JPEG_to_host_inputs`，点击 **Open in Find Window**。每份采集有三次命中，按开始时间从早到晚对应单图、双图、大图。搜索 `upload_ViT_aligner_span` 可看后半段。**Operator** 页汇总这三次请求。单卡进程未初始化分布式 rank，Rank ID 显示 -1。性能表采用 profiler 外独立计时的样本。

压缩包内的 `SHA256SUMS.txt` 逐个列出原文件校验值。在 Level 1 解压目录下，可运行下列命令重新生成主表的阶段与算子统计。将路径替换为本仓库附件分支的 `extract.py` 所在位置。

```bash
sha256sum -c SHA256SUMS.txt
python3 /path/to/extract.py . original pr59860 vllm plain prep fused serial graph nonorm nogate norotary
```

## 离线核对

在本目录用 Python 3 执行 `python3 check.py`。只依赖标准库。预期打印 `11 variants, 33 ranges, 660 timed samples, 32453 compute tasks OK`。这项检查核对采样和统计的一致性，不能替代设备精度测试。

| 文件 | 用法 |
| --- | --- |
| [summary.csv](summary.csv) · [samples.json](samples.json) | 每行一个配置和场景。JSON 中每个样本依次为主机准备、上传至完整 embedding、全程，单位 ms。使用中位数和最近秩 P95。包含输入 JPEG、patch、输出的 SHA-256 和输出比较。浮点余弦偶有末位舍入，汇总上限取 1。 |
| [round1.json](round1.json) | 首轮七组独立样本。与主表分开，采集使用 Level 0。主表与全部原图对应第二轮 Level 1。两轮计时都在 profiler 外。 |
| [ranges.csv](ranges.csv) | 每个场景另采一条 trace。按外层标记截取两段时间、计算任务数、指定 CANN API 调用数和计算任务耗时之和。外层含标记开销。 |
| [operators.csv](operators.csv) · [tasks.csv.gz](tasks.csv.gz) | 按场景、算子类型和 kernel 名分组，累计单位 µs。解压后逐任务记录起点相对外层标记的偏移及耗时，单位 ns。保留原始计时，省略绝对时刻、本机路径和进程元数据。 |
| [extract.py](extract.py) | 用 `PYTORCH_API` 确定窗口，以 `globalTaskId` 连接 `TASK` 和 `COMPUTE_TASK_INFO`，用 `STRING_IDS` 解析名称。各场景串行且完成前显式同步。按时间包含关系计数，不将嵌套调用时长相加。 |
| `*-timeline.jpeg` · `*-operator.jpeg` | MindStudio Insight 的完整应用窗口截图，隐藏了 Data Manager。Timeline 的 Find 按开始时间倒序，Operator 汇总三个场景。 |

## 复现环境

- 同一张 Ascend 950DT，CANN 9.3.0.P250，Python 3.12，torch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216，Pillow 11.3.0，Transformers 5.19.0。使用同一运行环境、可用的 Ascend Triton C++20 启动器和匹配的 NPU 依赖。CPU 配额为 12 核，无绑核。
- SGLang 使用 [父提交](https://github.com/sgl-project/sglang/commit/511e5c9f809ae66c0ee70c7860cf203526b2f9f8) 和 [实测 PR 提交](https://github.com/AkiYangDev/sglang/commit/273958c8fca6fcb4475ef073830b6e83f2344471)。原版与 PR 复用同一个已编译的 Rust 多模态扩展。当前 PR 的 [250dbda0](https://github.com/AkiYangDev/sglang/commit/250dbda0ea99e68253f174cb7ef5d85f9dd9e210) 与实测提交只差 HTTP 预热和相应测试。
- [vLLM 0.35.0](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) 与 [vLLM Ascend](https://github.com/vllm-project/vllm-ascend/commit/e5bdf431446c0dd2627f749f53d0a2d1715b43a4) 的 Python 实现及依赖放在相同运行环境中。导入日志版本为 `0.35.0+empty` 和 `0.30.0.post2.dev832+ge5bdf4314`。使用默认 CPU 归一化和原生 eager packed 路径，未测其他 processor 或服务端部署组合。
- 权重 DeepSeek-V4.1-Flash-1214，快照标识 `8108c1f477ea07125394e8be834696f6f9b13cfe`。使用 config、tokenizer、权重索引和其中 266 个视觉相关张量。输入取自 SGLang 示例目录中的 cat.jpeg 和 dog.jpeg，转 RGB、缩放、按质量 90 编为 JPEG。合成输入不计时。
- 公开脚本将实测容器路径改为环境变量，扩展使用 SGLang 的加载器，依赖由运行环境提供。原始测量用同一份父提交输出作为参考。下方复测直接用本次 original 结果。已在本地核对两轮全部重叠配置的输出哈希以及抽取脚本，路径整理后的入口未重新上卡。

## 运行顺序

先准备可导入对应版本的大模型框架环境，确保只暴露一张空闲 NPU。在同一工作目录执行，三个环境共用 `OUT`。把下面三个路径换成本地目录，前两个目录均为可运行的 SGLang 源码树，包含编译好的 Rust 扩展。

```bash
export BASE=/path/to/sglang-parent PR=/path/to/sglang-pr WEIGHTS=/path/to/DS1214
export OUT="$PWD/measurements"
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=8 ASCEND_RT_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 SGLANG_RUST_BUILD_MODE=never
export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=0
run_sg() {
    SG="$1" PYTHONPATH="$1/python:${PYTHONPATH:-}" MODE="$2" TAG="$3" python3 -Bu benchmark.py
}
run_sg "$BASE" base original
run_sg "$PR" pr pr59860
for mode in plain prep fused serial graph nonorm nogate norotary; do
    run_sg "$PR" "$mode" "$mode"
done
# 在能导入上述 vLLM 和 vLLM Ascend 的环境中执行，SG 仅用于读取配置解析脚本和示例图片
SG="$BASE" MODE=vl TAG=vllm python3 -Bu benchmark.py
# 在新目录生成两张表，避免覆盖随附结果
mkdir -p replay
(cd replay && python3 ../extract.py "$OUT" original pr59860 vllm plain prep fused serial graph nonorm nogate norotary)
```

每个进程应输出三行 `BENCH` 和 `SUCCESS <tag>`。确认 original、plain、fused 的 backend 是 rust，其他 SGLang 组是 npu。每个 tag 使用新的输出子目录，重复试验请换一个 OUT。为方便检查，脚本也会在 OUT 下保存中间张量，计时不包含写盘和校验。导入 MindStudio 时选择对应 tag 下的 `*_ascend_pt` 文件夹。

## 配置说明

| tag | 相对完整 PR eager 的变化 |
| --- | --- |
| original | 原版 SGLang，Rust 预处理，原生 ViT |
| plain | PR，Rust 预处理，原生 ViT |
| prep | PR，NPU 预处理，原生 ViT |
| fused | PR，Rust 预处理，融合 ViT，允许打包 |
| serial | PR，NPU 预处理，融合 ViT，只关闭多图打包 |
| pr59860 | PR，NPU 预处理，融合 ViT，允许打包，关闭图回放 |
| graph | 在完整 PR eager 上设置图缓存容量为 4，记录图条目数 |
| nonorm | 单独把融合残差和 RMSNorm 换回原生加法与 norm |
| nogate | 单独把融合 SiLU 和乘法换回 PyTorch 两步计算 |
| norotary | 单独把融合 QKV 拆分及旋转换回原生旋转，输出连续 Q、K、V |
| vllm | 独立对照，vLLM 原生处理器和 Ascend 视觉塔 |

对照组用进程内替换隔离单个变量，只用于诊断。这些 tag 并非产品启动参数。图回放和图片预处理分别独立控制。比较样本时先核对 JPEG 哈希、网格、patch 和输出行数。
