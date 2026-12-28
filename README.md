# DeepSeek V4.1 在 Ascend 上的多模态推理

从[一条多模态请求在 SGLang 中的完整生命周期](05-lifecycle.md)开始。示例里红图占 202 个位置，加上提问和模板，接口共计入 222 个输入位置。若想先理解 token、向量和注意力，先读[概念入门](00-introduction.md)前五节。想评审代码，可以直接进入各篇的「源码精读」，按截图里的红框、行号和提交链接核对实现。

| 主题 | 对应文章 |
| --- | --- |
| 草稿验证、缓存提交与图像行对齐 | [多模态与投机解码](09-speculative.md) 第 2 至 4 节 |
| 图文请求的组批与首段返回时间 | [调度与首 Token 延迟](07-scheduling.md) 第 3 至 5 节 |
| 重复请求的前端预处理耗时 | [多模态缓存](06-cache.md) 第 1、5 节 |
| 分块预填充时的图像切片 | [图像输入与拼接](01-inputs.md) 第 4 节 |
| 四张卡分担两张图片的视觉编码 | [多图与多卡并行](02-parallel.md) 第 2 节 |
| 80 张新照片中有 56 张复用了执行图 | [融合与图回放](03-graphs.md) 第 1 节 |
| 中间舍入对 BF16 结果的影响 | [视觉算子与精度](04-kernels.md) 第 2 节 |
| MindStudio 时间线上的残差归一化与视觉路径复测 | [多模态性能优化](08-profiling.md) 第 2–7 节 |

## 完整目录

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
