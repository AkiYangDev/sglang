# Previous two-engine comparison on Ascend 910C

在同一张 Ascend 910C 上处理 DeepSeek V4.1 的图片输入，**SGLang 在 10 组输入上的视觉耗时 P50 比 vLLM Ascend 低 22.9%～42.0%**。单张 574 × 424 JPEG 从 32.90 ms 降到 20.04 ms，每次请求少用 12.86 ms。

- **单图两段都快。** 这张 JPEG 在图片准备阶段平均节省 7.06 ms，从处理器返回到设备同步完成又节省 5.77 ms。
- **三张小图主要快在准备阶段。** 平均节省的 25.09 ms 中，有 21.73 ms 来自图片准备，占 86.6%。
- **大图最耗时的算子，未必是两边差距最大的算子。** 2400 × 1700 JPEG 的 32 层注意力都花了约 140 ms，只差 0.50 ms。拆分 QKV 和旋转位置编码这一组就相差 6.53 ms。

[下载资料包，含两个原始 profiling、16 张 Insight 截图、逐次计时和复算脚本](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/MindStudio-910C.zip) · [在线查看全部数据](https://github.com/AkiYangDev/sglang/tree/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines) · [架构设计 #48](https://github.com/AkiYangDev/sglang/issues/48) · [SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) · [算子 #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291)

## 1. 一次请求从图片字节到视觉向量要多久

从内存中读取 JPEG 或 PNG 字节开始，到设备完成同步、所有图片的视觉向量可用为止。多图按**整条视觉路径**计时。两边用同一份权重和图片，TP1，每次只处理一个请求，关闭图回放和跨请求视觉向量复用。计时不含网络、排队、语言模型 prefill 或生成。

**以 vLLM Ascend 为基线。** 表中先列 vLLM Ascend，再列 SGLang。少用的时间等于前者减后者，降幅等于少用的时间除以基线耗时。差值和百分比用未舍入数据计算。

| 图片输入（宽 × 高，像素） | vLLM Ascend P50（ms） | SGLang P50（ms） | P50 节省（ms） | P50 降幅 |
| --- | ---: | ---: | ---: | ---: |
| 574 × 424 JPEG | 32.90 | 20.04 | 12.86 | **39.1%** |
| 424 × 574 JPEG | 32.85 | 19.98 | 12.87 | **39.2%** |
| 574 × 424 PNG | 37.22 | 21.57 | 15.65 | **42.0%** |
| 573 × 424 JPEG | 33.04 | 20.09 | 12.95 | **39.2%** |
| 双图 | 54.77 | 36.87 | 17.90 | **32.7%** |
| 三张小图 | 78.37 | 53.24 | 25.13 | **32.1%** |
| 2400 × 1700 JPEG | 267.81 | 200.32 | 67.49 | **25.2%** |
| 2400 × 1700 PNG | 332.74 | 227.01 | 105.73 | **31.8%** |
| 大图和方图 | 397.01 | 296.81 | 100.21 | **25.2%** |
| 混合三图 | 504.90 | 389.36 | 115.55 | **22.9%** |

双图是 574 × 424 横图和 424 × 574 竖图。三张小图按横、竖、横排列。混合三图依次为 2400 × 1700、424 × 574 和 1792 × 896。方图为 1050 × 1050。多图均用 JPEG。

**哪组降幅最大，哪组节省时间最多？** 574 × 424 PNG 的相对降幅最大，达到 42.0%。混合三图的降幅为 22.9%，但一次请求少用 115.55 ms，是十组中节省时间最多的一组。

<details>
<summary>展开看 10 组 P95 对比（ms）</summary>

| 图片输入（宽 × 高，像素） | vLLM Ascend P95（ms） | SGLang P95（ms） | P95 节省（ms） | P95 降幅 |
| --- | ---: | ---: | ---: | ---: |
| 574 × 424 JPEG | 33.04 | 20.12 | 12.92 | **39.1%** |
| 424 × 574 JPEG | 33.07 | 20.14 | 12.92 | **39.1%** |
| 574 × 424 PNG | 37.44 | 21.66 | 15.79 | **42.2%** |
| 573 × 424 JPEG | 33.43 | 20.16 | 13.27 | **39.7%** |
| 双图 | 55.68 | 37.22 | 18.46 | **33.2%** |
| 三张小图 | 80.83 | 54.24 | 26.59 | **32.9%** |
| 2400 × 1700 JPEG | 272.87 | 203.86 | 69.01 | **25.3%** |
| 2400 × 1700 PNG | 340.42 | 228.86 | 111.56 | **32.8%** |
| 大图和方图 | 401.32 | 299.46 | 101.86 | **25.4%** |
| 混合三图 | 510.83 | 396.06 | 114.77 | **22.5%** |

每个输入在每个框架上各测 40 次，P95 取耗时从小到大第 38 个值。样本量较小，P95 对少数慢请求敏感。

</details>

计时期间关闭 profiler。两边各启动两次，每次每组预热 8 次、计时 20 次，共 800 次正式计时。SGLang 开启设备缩放和视觉融合。vLLM Ascend 在现有运行时上加载指定版本的视觉源码，两边 PyTorch 版本不同。完整配置在第 6 节。

## 2. 平均省下的时间，多少来自图片准备

我们在图片处理器返回时记一次时间，将同一个请求分成两段。

1. **图片准备**（`host_prepare`）从图片字节开始，到处理器返回为止。
2. **视觉前向与同步**（`vision_sync`）从处理器返回到设备同步完成，包含剩余的图像处理、传输、ViT、投影、组装图像向量和设备同步。

### 先看一张 574 × 424 JPEG

| 574 × 424 JPEG | vLLM Ascend 均值（ms） | SGLang 均值（ms） | 平均少用（ms） |
| --- | ---: | ---: | ---: |
| 图片准备 | 8.55 | 1.48 | 7.06 |
| 视觉前向与同步 | 24.30 | 18.53 | 5.77 |
| **整条视觉路径** | 32.85 | 20.02 | 12.83 |

这一节用同一批 40 次请求的**均值**，两段节省的时间可以相加。单图平均少用 **7.06 + 5.77 = 12.83 ms**。第 1 节的 **12.86 ms** 是两边整体 P50 的差值，两个阶段各自的 P50 不能直接相加。

### 再看多图和大图

| 视觉输入 | 准备阶段节省（ms） | 前向与同步节省（ms） | 平均共节省（ms） | 准备阶段贡献占比 |
| --- | ---: | ---: | ---: | ---: |
| 574 × 424 JPEG | 7.06 | 5.77 | 12.83 | 55.1% |
| 424 × 574 JPEG | 7.04 | 5.82 | 12.85 | 54.7% |
| 574 × 424 PNG | 9.69 | 5.94 | 15.63 | 62.0% |
| 573 × 424 JPEG | 7.15 | 5.94 | 13.08 | 54.6% |
| 双图 | 14.19 | 3.33 | 17.53 | 81.0% |
| 三张小图 | 21.73 | 3.36 | 25.09 | 86.6% |
| 2400 × 1700 JPEG | 57.16 | 10.65 | 67.81 | 84.3% |
| 2400 × 1700 PNG | 100.50 | 6.00 | 106.50 | 94.4% |
| 大图和方图 | 74.22 | 24.59 | 98.81 | 75.1% |
| 混合三图 | 84.89 | 30.89 | 115.79 | 73.3% |

最后一列是“准备阶段平均节省时间 ÷ 请求平均节省时间”。大图 PNG 的 94.4% 表示**总收益中有 94.4% 来自图片准备**。这组输入的请求 P50 降幅是 31.8%。

**两边在哪里做缩放？** [vLLM 的处理器](https://github.com/vllm-project/vllm/blob/9d49a78b231fb8d2a278f59806f1d506927d3a46/vllm/models/deepseek_v41/common/mm_preprocess.py) 在主机上用 Pillow 缩放或补边，用 NumPy 重排图块，再查表归一化。[SGLang 的 NPU 路径](https://github.com/sgl-project/sglang/blob/995857af017a051ae91ee5fc9ebe90f5cf618cf0/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py) 可以并行准备多张图。符合条件的输入以 RGB 字节传到设备上，再做缩放、归一化和排列。

这会把部分工作移到第二段。把两段放在一起看，十组输入的第二段平均耗时也都下降了。[逐次耗时](https://github.com/AkiYangDev/sglang/blob/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/samples.csv) · [阶段差值](https://github.com/AkiYangDev/sglang/blob/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/stage-deltas.csv)

## 3. 视觉编码器里，哪些算子更快

下面用独立采集的 profiling 解释第二段。每次先把 32 层内同一组设备任务的耗时相加，再取 3 次采集的中位数。这些任务属于第二段，**不能把算子节省的时间再加到第 2 节的请求收益上**。

| 574 × 424 JPEG · 32 层 | vLLM Ascend（ms） | SGLang（ms） | 耗时更低的一方 |
| --- | ---: | ---: | ---: |
| QKV 拆分与 RoPE | 2.74 | 1.13 | **SGLang** 少用 1.61 ms |
| 残差加法与 RMSNorm | 1.87 | 1.10 | **SGLang** 少用 0.77 ms |
| 注意力 FIA | 6.64 | 6.36 | **SGLang** 少用 0.28 ms |
| 门控激活 | 0.87 | 0.93 | **vLLM Ascend** 少用 0.06 ms |

| 2400 × 1700 JPEG · 32 层 | vLLM Ascend（ms） | SGLang（ms） | 耗时更低的一方 |
| --- | ---: | ---: | ---: |
| QKV 拆分与 RoPE | 11.86 | 5.33 | **SGLang** 少用 6.53 ms |
| 残差加法与 RMSNorm | 5.82 | 3.57 | **SGLang** 少用 2.25 ms |
| 注意力 FIA | 140.89 | 140.39 | **SGLang** 少用 0.50 ms |
| 门控激活 | 3.67 | 3.98 | **vLLM Ascend** 少用 0.31 ms |

差距最大的两组都减少了每层的设备任务数。

| 单张图片经过 32 层 ViT | vLLM Ascend 任务数（个） | SGLang 任务数（个） | 每层变化 |
| --- | ---: | ---: | --- |
| QKV 拆分与旋转位置编码（RoPE） | 288 | 32 | 9 个合成 1 个 |
| 残差加法与 RMSNorm | 128 | 64 | 两处各从 2 个合成 1 个 |

这两组算子的耗时差相加，小图约 **2.38 ms**，大图约 **8.78 ms**。门控激活则是 vLLM Ascend 的 SwiGLU 更快，大图上少用 0.31 ms。[逐次任务统计](https://github.com/AkiYangDev/sglang/blob/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/kernel-groups.csv)

## 4. 三张小图，为什么矩阵乘更慢，整个请求仍然更快

看三张小图的两条代表时间线。每边从 3 次采集中取整条请求耗时居中的一次。设备计算活跃时间按所有计算任务的时间区间合并，重叠部分只计一次。矩阵乘已包含在内。

| 三张小图 · 采集样本 | vLLM Ascend（ms） | SGLang（ms） | 耗时更低的一方 |
| --- | ---: | ---: | --- |
| 图片准备 | 23.96 | 2.56 | SGLang |
| 视觉前向与同步 | 56.68 | 52.43 | SGLang |
| 其中，设备计算活跃时间 | 48.41 | 48.73 | vLLM Ascend |
| 其中，矩阵乘累计时间 | 18.30 | 22.23 | vLLM Ascend |
| **整条请求** | **80.69** | **55.04** | **SGLang** |

SGLang 为控制 BF16 舍入差异，保留了部分逐图投影。这个样本里，SGLang 的矩阵乘多花了 3.93 ms，但图片准备少花了约 21.40 ms。关闭 profiler 后，三张小图的请求 P50 仍从 78.37 ms 降到 53.24 ms。

<details>
<summary>展开查看三张小图的两条原始时间线（同为 101 ms 视窗）</summary>

**三张小图 · 横轴视窗宽度 101 ms**

vLLM Ascend · `vl50_triple_2` · 白框内请求耗时 **80.69 ms**

![vLLM Ascend vl50_triple_2 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-triple.png)

SGLang · `sg50_triple_0` · 白框内请求耗时 **55.04 ms**

![SGLang sg50_triple_0 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-triple.png)

</details>

## 5. 对照 MindStudio Insight 截图，怎样读出同一段耗时

### 先看完整请求，单位为毫秒（ms）

白框对应一条请求，框外是相邻请求。截图中的 **52 ms 是横轴显示范围**。选中请求的实际耗时见下方 **Wall Duration**。开启 profiler 后会增加采集开销，尤其影响小图。第 1 节的请求耗时取自独立计时。

| 单图截图中的请求 | 图片准备（ms） | 视觉前向与同步（ms） | 白框总耗时（ms） |
| --- | ---: | ---: | ---: |
| vLLM Ascend | 9.33 | 32.26 | 41.70 |
| SGLang | 1.77 | 22.02 | 23.84 |

两个阶段分别打点，白框还覆盖打点之间的间隔，因此两段之和可能略小于白框总耗时。

**574 × 424 JPEG · 横轴视窗宽度 52 ms**

vLLM Ascend · `vl50_single_1` · 白框内请求耗时 **41.70 ms**

![vLLM Ascend vl50_single_1 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-single.png)

SGLang · `sg50_single_1` · 白框内请求耗时 **23.84 ms**

![SGLang sg50_single_1 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-single.png)

### 再看第 16 层，单位为微秒（µs）

**1 ms = 1,000 µs。** 以下局部截图都来自上面这对单图请求。Slice Detail 只显示选中的一个任务。对比融合前后的同一组工作，需要把组内所有任务算进去。下面的累计值只加任务本身的耗时，不含任务间隙。

**QKV 拆分和 RoPE。** 沿硬件流找到 QKV 投影的矩阵乘和后面的 `FusedInferAttentionScore`，只统计这两个任务之间的部分。

[vLLM Ascend](https://github.com/vllm-project/vllm-ascend/blob/d07c071d2fecd04d62667bf78008c6331f3a1dbf/vllm_ascend/models/deepseek_v41/vision.py) 先组装 Q、K，再做旋转位置编码。每层的时间线上能看到 3 次 Slice、1 次 Pack、2 次 Cast、2 次 ConcatD 和 1 次 RotaryPositionEmbedding。[SGLang 调用的算子](https://github.com/sgl-project/sgl-kernel-npu/blob/fed157c2912974e75ea77daa3ed01f8ab24f6b90/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py) 在拆分时对 Q、K 应用旋转位置编码，同时写出 V，流上只剩一个 `_split_rotary_kernel`。

vLLM Ascend 高亮的旋转任务耗时 21.72 µs，单看这一个任务，比 SGLang 的融合任务短。把另外 8 个任务也计入，同一组工作是 **84.52 µs 对 35.62 µs**，SGLang 少用 **48.90 µs**。

**第 16 层 · 横轴视窗宽度 640 µs**

vLLM Ascend · 9 个任务合计 **84.52 µs**，其中选中任务为 21.72 µs

![vLLM Ascend · QKV + RoPE · 640 µs](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-rope.png)

SGLang · 1 个任务合计 **35.62 µs**

![SGLang · QKV + RoPE · 640 µs](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-rope.png)

**残差加法与归一化。** 每层有两处残差连接。下图只看注意力输出投影之后的一处。vLLM Ascend 先做 Add，再做 RmsNorm。SGLang 的 `_add_rmsnorm_kernel` 同时输出更新后的残差和归一化结果。这组任务从 vLLM Ascend 的 31.20 µs 降到 SGLang 的 19.90 µs。第 3 节的 32 层统计包含每层两处，不含初始归一化。

**第 16 层 · 横轴视窗宽度 220 µs**

vLLM Ascend · 2 个任务合计 **31.20 µs**，其中选中任务为 21.46 µs

![vLLM Ascend · Residual + RMSNorm · 220 µs](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-norm.png)

SGLang · 1 个任务合计 **19.90 µs**

![SGLang · Residual + RMSNorm · 220 µs](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-norm.png)

<details>
<summary>展开查看第 16 层注意力，以及双图、大图和混合三图的原始时间线</summary>

**第 16 层 · 横轴视窗宽度 1,260 µs**

vLLM Ascend · 1 个任务合计 **209.16 µs**

![vLLM Ascend · FIA · 1.26 ms](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-block.png)

SGLang · 1 个任务合计 **196.24 µs**

![SGLang · FIA · 1.26 ms](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-block.png)

**双图 · 横轴视窗宽度 72 ms**

vLLM Ascend · `vl50_pair_0` · 白框内请求耗时 **57.62 ms**

![vLLM Ascend vl50_pair_0 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-pair.png)

SGLang · `sg50_pair_1` · 白框内请求耗时 **37.91 ms**

![SGLang sg50_pair_1 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-pair.png)

**2400 × 1700 JPEG · 横轴视窗宽度 338 ms**

vLLM Ascend · `vl50_large_0` · 白框内请求耗时 **272.31 ms**

![vLLM Ascend vl50_large_0 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-large.png)

SGLang · `sg50_large_2` · 白框内请求耗时 **200.29 ms**

![SGLang sg50_large_2 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-large.png)

**混合三图 · 横轴视窗宽度 626 ms**

vLLM Ascend · `vl50_mixed_0` · 白框内请求耗时 **504.25 ms**

![vLLM Ascend vl50_mixed_0 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vl50-mixed.png)

SGLang · `sg50_mixed_0` · 白框内请求耗时 **392.25 ms**

![SGLang sg50_mixed_0 in MindStudio Insight](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/sg50-mixed.png)

</details>

## 6. 软件版本、向量一致性和复查方法

| 项目 | 本次配置 |
| --- | --- |
| 硬件与软件 | 同一张 Ascend 910C 的同一逻辑设备，CANN 9.3.0.P253 B200，TP1，相同 CPU 亲和性与配额，PyTorch CPU 线程数为 2 |
| SGLang | [`995857af01`](https://github.com/sgl-project/sglang/commit/995857af017a051ae91ee5fc9ebe90f5cf618cf0) 和 [sgl-kernel-npu `fed157c291`](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)，PyTorch 2.15.0，torch_npu 2.15.0.dev20261120，auto 处理器、Rust 扩展、设备缩放和视觉融合开启 |
| vLLM Ascend | [`d07c071d2f`](https://github.com/vllm-project/vllm-ascend/commit/d07c071d2fecd04d62667bf78008c6331f3a1dbf) 与 [vLLM `9d49a78b23`](https://github.com/vllm-project/vllm/commit/9d49a78b231fb8d2a278f59806f1d506927d3a46) 的视觉源码，装载在现有 vLLM 0.34.0 / vLLM Ascend 0.34.0rc2.dev142 环境，沿用该环境的 ImageMediaIO，多图解码线程最多 4 个。PyTorch 2.13.0，torch_npu 2.13.0.post1 |
| 测量入口 | SGLang 用 `process_mm_data_async` 和 `get_image_feature`。vLLM Ascend 用 `ImageMediaIO`、`DeepseekV4VLProcessor` 和 `_process_image_input` |
| 运行顺序 | vLLM Ascend → SGLang → SGLang → vLLM Ascend。每轮每组先预热 8 次，再计时 20 次。关闭图回放，不复用跨请求视觉向量 |
| 输入与输出 | 两边使用同一份 266 个视觉权重张量，逐张核对图片哈希、输出形状与图像位置数 |

两边 PyTorch 和运行时有差异。vLLM Ascend 本次更新的是[列出的视觉源码文件](https://github.com/AkiYangDev/sglang/blob/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/vision-sources.csv)，没有重建整套主线环境。以上差距是这两套配置的实测结果，不能全部归因于某个 PR。

两轮各自的向量哈希一致，也都匹配[先前保存的对应输出](https://github.com/AkiYangDev/sglang/blob/88a2bb06954f42c2bd558c32da06eb853e07a3fd/vision-path/outputs.csv)。跨框架向量有差异，按相同哈希对应的 FP64 比较结果，最低余弦相似度为 0.99925。本次只测视觉链路，不能据此判断整模答题精度。

**复查步骤**

1. [下载并解压附件](https://raw.githubusercontent.com/AkiYangDev/sglang/0f875ae4a5b6933b8414ced92252c0dc61e5b8cc/vision-timelines/MindStudio-910C.zip)。用 MindStudio Insight 26.3.0 分别打开 `sg50_ascend_pt` 和 `vl50_ascend_pt`，在 Timeline 搜索 `sg50_single_1` 与 `vl50_single_1`。用 `kernel-shots.csv` 中的原始时间戳定位第 16 层。
2. 在解压目录运行下面两条命令。只需要 Python 3.10 或更新版本，无需 NPU。第一条校验 800 次计时、30 个采集窗口和 10 张请求截图。第二条复算两个阶段的差值、12 个单图与大图算子统计，并核验 6 张设备流截图。

```bash
python verify.py
python breakdown.py
```

附件保留原始 DB、trace JSON、kernel 明细、算子统计和采集配置。未打包模型权重和输入图片。第 5 节的微秒数取自原始 DB，按 `kernel-shots.csv` 的时间戳定位选中任务。QKV 组取投影和注意力之间的设备任务，残差组取输出投影和下一次 MLP 投影之间的设备任务。每个窗口按主机侧 CANN API 的启动时间归属对应任务，设备计算活跃时间对重叠区间只计一次。