# DeepSeek V4.1 在 Ascend 上的多模态推理

从像素到首个 token，沿一条请求阅读四份实现。每篇可以独立阅读，代码链接固定在该篇对应的提交。

- [[图解入门] DeepSeek V4.1 多模态推理｜一张照片怎样变成模型读到的 206 个位置](00-introduction.md)
- [[设计文档 1/4] DeepSeek V4.1 在 Ascend 上的图像输入、分块拼接与 MoE 路由｜SGLang #59860](01-inputs.md)
- [[设计文档 2/4] DeepSeek V4.1 多图打包、单图分片与跨卡计划协商｜SGLang #62102](02-parallel.md)
- [[设计文档 3/4] DeepSeek V4.1 视觉算子融合、NPU 录图与回放｜SGLang #62103](03-graphs.md)
- [[设计文档 4/4] DeepSeek V4.1 视觉算子的实现与 BF16 精度边界｜sgl-kernel-npu #1291](04-kernels.md)

图解为本系列绘制。代码截图取自链接所示的 GitHub 版本，调整了字号与显示区域，红框为阅读标注。截图下可展开相应片段，保留源码内容并去除公共缩进。
