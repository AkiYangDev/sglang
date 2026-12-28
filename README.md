# DeepSeek V4.1 在 Ascend 上的多模态推理

从[一条多模态请求在 SGLang 中的完整生命周期](05-lifecycle.md)开始。示例里红图占 202 个位置，加上提问和模板，接口共计入 222 个输入位置。若想先理解 token、向量和注意力，先读[概念入门](00-introduction.md)前五节。源码截图中的红框标出要读的行，文件名链接指向实验或分析时的版本。

## 沿着一条图文请求读

| 观察到的现象 | 对应记录 |
| --- | --- |
| 交换两张图，总数都是 413，第二张图的起点却变了 | [SGLang 多模态模型的 GPU 与 NPU 后端设计对比](21-backends.md) |
| 34,676 字节的 JPEG 解码后变为 730,128 字节的像素 | [从 JPEG 到 NPU 的数据传输与预处理优化](20-jpeg.md) |
| 横竖图能共用执行图，语言模型里却相差四个位置 | [多模态推理中的动态形状与执行图管理](19-shapes.md) |
| CPU 已经提交投影，NPU 还在算注意力 | [多模态推理中的 CPU 与 NPU 流水并行](18-pipeline.md) |
| 第二张图先算完，交给语言模型时如何保留原顺序 | [多模态推理中的 Encoder、Prefill 与 Decode 分离](14-epd.md) |
| 同一条三图请求，有时等七秒，有时不到一秒 | [多模态混合请求的负载均衡与长尾延迟](13-load-balancing.md) |
| 八条请求的图片和长度都在变，显存读数却没变 | [多模态推理中的显存占用与容量规划](12-memory.md) |
| 图片顺序调换后，最后一个颜色词答错 | [多模态推理的精度验证与问题定位](11-accuracy.md) |
| 两套框架的图片调度、向量拼接与设备时间线 | [SGLang 与 vLLM Ascend 多模态架构对比](10-architecture.md) |
| 一张图在接口里占了多少个位置 | [请求生命周期](05-lifecycle.md) 第 2 节推导 202，第 8 节按请求编号跟踪返回 |
| 同一张图第二轮仍然慢 | [三层缓存](06-cache.md) 逐轮核对切图、视觉编码和前缀复用 |
| 第一个字出现得早，后面停了一会儿 | [调度与首段延迟](07-scheduling.md) 对照先后两段的客户端时间戳 |
| 视觉编码重复运行，想定位开销 | [MindStudio Profiling](08-profiling.md) 从任务 24 找到源码，复算优化前后耗时 |
| 看图回答时一次验证多个字 | [投机解码](09-speculative.md) 核对两轮之间的输出与缓存位置 |

缓存篇统计 H20 上的进程内调用，调度篇统计八卡服务的客户端请求，Profiling 篇统计 Ascend 910C 上的视觉路径。三组数据各自有独立的基线和计时范围。投机篇用 CPU 复核候选接收规则，尚无带图整模测速。

## 图像、视频与音频输入

前两篇用 Qwen3-VL，第三篇用 Qwen2-Audio。示例直接检查送入模型的数据，各有配套的 CPU 实验。网格、抽帧和压缩比例取决于具体模型。

| 观察到的现象 | 对应记录 |
| --- | --- |
| 六个视觉位置排成两行三列，续写坐标比下标小了 3 | [Qwen3-VL 的图文位置编码与续写坐标](15-mrope.md) |
| 指示灯亮了 125 毫秒，抽出的画面里没亮 | [SGLang 的视频抽帧与时间定位](16-video.md) |
| 两段录音补齐后形状一样，分别占 25 和 26 个位置 | [Qwen2-Audio 的录音长度、有效帧与音频占位符](17-audio.md) |

## 视觉编码的实现

| 主题 | 对应文章 |
| --- | --- |
| 分块预填充时的图像切片 | [图像输入与拼接](01-inputs.md) 第 4 节 |
| 四张卡分担两张图片的视觉编码 | [多图与多卡并行](02-parallel.md) 第 2 节 |
| 80 张新照片中有 56 张复用了执行图 | [融合与图回放](03-graphs.md) 第 1 节 |
| 中间舍入对 BF16 结果的影响 | [视觉算子与精度](04-kernels.md) 第 2 节 |

## 完整目录

- [SGLang 多模态模型的 GPU 与 NPU 后端设计对比](21-backends.md)
- [从 JPEG 到 NPU 的数据传输与预处理优化](20-jpeg.md)
- [多模态推理中的动态形状与执行图管理](19-shapes.md)
- [多模态推理中的 CPU 与 NPU 流水并行](18-pipeline.md)
- [Qwen3-VL 的图文位置编码与续写坐标](15-mrope.md)
- [SGLang 的视频抽帧与时间定位](16-video.md)
- [Qwen2-Audio 的录音长度、有效帧与音频占位符](17-audio.md)
- [多模态推理中的 Encoder、Prefill 与 Decode 分离](14-epd.md)
- [多模态混合请求的负载均衡与长尾延迟](13-load-balancing.md)
- [多模态推理中的显存占用与容量规划](12-memory.md)
- [多模态推理的精度验证与问题定位](11-accuracy.md)
- [SGLang 与 vLLM Ascend 多模态架构对比](10-architecture.md)
- [一条多模态请求在 SGLang 中的完整生命周期](05-lifecycle.md)
- [SGLang 多模态请求中的三层缓存](06-cache.md)
- [多模态请求的调度与首 Token 延迟优化](07-scheduling.md)
- [多模态与投机解码的协同设计](09-speculative.md)
- [从 MindStudio Profiling 到多模态性能优化](08-profiling.md)
- [DeepSeek V4.1 的图像编码与图文输入](00-introduction.md)
- [DeepSeek V4.1 在 Ascend 上的图像输入与 MoE 路由](01-inputs.md)
- [DeepSeek V4.1 在 Ascend 上的多图打包与单图分片](02-parallel.md)
- [DeepSeek V4.1 视觉编码器的算子融合与 NPU 图回放](03-graphs.md)
- [DeepSeek V4.1 视觉算子的 BF16 舍入与精度验证](04-kernels.md)

图解为本系列绘制。代码截图取自链接所示的 GitHub 版本，调整了字号与显示区域，红框为阅读标注。截图下可展开相应片段，保留源码内容并去除公共缩进。
