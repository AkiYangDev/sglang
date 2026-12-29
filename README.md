# DeepSeek V4.1 Flash 1214 多模态架构实验

下载本目录后，直接用浏览器打开 [interactive.html](interactive.html)。页面内嵌全部演示数据，离线可用。上半部分可以查看第一次注意力更新和 32 层视觉网络的逐位置差异。下半部分点一个位置，就能看到它来自哪些图块。图块、内容向量、图像段位置都从 1 开始编号。

## 复现图像布局和路由算例

示例使用 Python 3.12、PyTorch 2.15.0 CPU、Pillow 和 NumPy。进入解压目录，在独立 Python 环境中运行以下命令。

```bash
python -m pip install torch numpy pillow
python trace41.py > check.json
```

首次运行需要能访问 Hugging Face 和 GitHub。[manifest.json](manifest.json) 列出下载的公开文件及 SHA-256。请先审阅其中的 Python 源码，脚本校验文件后会调用这些模块。参考结果见 [results.json](results.json)。

- 两个处理器的 PIL 路径会生成图块、网格和位置类型，脚本在给定样例上逐项核对。横图为 202 个位置，竖图为 211 个。布局里正数表示内容编号，−1、−2、−3 分别表示图像开始、换行和结束。
- 用单通道图块编号读取 Aligner 第一层输入。使用 PyTorch meta 张量另查 32 层形状。此步骤无需模型权重。
- 从固定版本的官方代码提取图像段填充和 Gate.forward 方法。路由算例用 PyTorch 线性层和构造参数，让相同输入的三个分数分别为 0.9、0.8、0.7。专家编号从 0 开始。文字选中 0 和 1，图像选中 2 和 0。

## 复现实际视觉权重实验

```bash
python ranges.py
python real.py
```

[ranges.py](ranges.py) 从[官方 1214 权重](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)读取 34 个分片中的视觉张量，约 971 MB。需要支持 HTTP Range 的网络，若服务器返回整个分片，程序会停止。默认目录为当前目录的 `cache` 子目录，设置了 `DEV_DOWNLOADS` 时用其下的 `cache`。下载后与 [hashes.json](hashes.json) 对比，散列覆盖每个分片提取出的张量描述及 BF16 数据。本包不含权重。

[real.py](real.py) 逐层加载权重，在 CPU 上以 FP32 运行。第一张图为 640 × 320 纯红 PNG，第二张仅将左上角 6 × 6 像素改成纯蓝。两图分别预处理，转 FP32 前的图块是 BF16。程序逐步输出阶段名、数值不同的位置数、差值均方根超过 1e-6 的位置数、首尾位置的差值均方根。对照 [real.log](real.log) 和 [vision.json](vision.json)。再次运行会覆盖本地 vision.json，建议保留原文件作对照。

`attention_1` 取第一层注意力加残差之后的输出，`block_1` 包含前馈网络。`aligner` 的最后一行是右下角，`span` 的最后一行是结束向量，右下角对应 `span.rms[199]`。相同配置下两轮结果文件一致，其他 CPU、库版本或并行度的末位数值可能不同。本实验在图像段结束，没有加载语言主干。

## 更新图表

```bash
python figures.py
python explore.py
```

第一条命令输出 SVG，第二条重新生成离线交互图。文章使用的 PNG 和 GitHub 代码页红框截图保存在 [plates](plates)。[SGLang 源码版本](https://github.com/sgl-project/sglang/tree/e0e9c60683fce2f05ad4154b60da2f8a552c710e/python/sglang/srt)固定到同一提交。
