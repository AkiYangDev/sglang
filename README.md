# 一张图片的视觉 Token 数量与计算开销

计算对象固定到 [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)。直接用浏览器打开 [interactive.html](interactive.html)，无需安装依赖或上传图片。输入原图宽高即可比较单张、两张独立输入和两种拼法。每个输入边长允许 1 到 16,384 像素，这是页面的输入范围。

## 算图块、位置和理论矩阵运算量

在解压目录使用 Python 3.12 独立环境。首次运行会读取 [manifest.json](manifest.json) 列出的五份公开文件，校验 SHA-256 后加载模块。请先审阅源码。输出文件写入当前目录，重跑会覆盖同名结果。

```bash
python -m pip install torch numpy pillow
python cost.py
python validate.py
```

[cost.py](cost.py) 对照官方和 SGLang 两份尺寸规划函数。输入按宽、高，网格按行、列。示例 `756 × 420` 的输出为 1,620 块、180 个内容向量、192 个图像位置。可用 `python -c "from cost import estimate; print(estimate(756,420))"` 查看单个尺寸。

[sizes.json](sizes.json) 保存文中涉及的尺寸。每次乘、加各算一次浮点运算。普通线性层按 2 × 行数 × 输入维数 × 输出维数计算，注意力匹配与加权求和按每层 4 × 图块数的平方 × 视觉宽度计算。忽略偏置、归一化、激活、位置旋转、Softmax、像素处理和内存访问，语言主干另计。

[validate.py](validate.py) 生成 791 组尺寸，含对齐边界、单图上限附近和固定种子的随机尺寸。[validation.json](validation.json) 每一行依次是宽、高、图块行数、图块列数、合并后行数、合并后列数、单图位置、单图矩阵 FLOPs、横拼位置、横拼矩阵 FLOPs、竖拼位置、竖拼矩阵 FLOPs。计算器对这 791 组的上述字段逐项核对过。

## 验证真实视觉前向计算

```bash
python ranges.py
python measure.py
```

权重单独下载，约 971 MB。脚本仅读取官方分片中的视觉张量，网络需支持 HTTP Range。默认存放在 cache 目录，配置 DEV_DOWNLOADS 时使用相应根目录下的 cache。校验 [hashes.json](hashes.json) 后逐层载入。[measure.py](measure.py) 生成两张 756 × 420 的柱状图和[拼图](charts.png)，对照两套 PIL 预处理，运行官方视觉层，最后把实际 Aligner 输出交给官方图像段拼装函数。仅记录算子输入形状，不把 CPU 运行时间外推到 NPU。

[observed.json](observed.json) 的 operations 依次对应左图、右图和拼图。线性层条目为类别、行数、输入维度和输出维度。attention 条目为类别、头数、图块数和头维度。每张图 163 条记录，32 层各 5 条，另有图块投影和 Aligner 两层。计算出的主要矩阵运算量须与 cost.py 完全相等。

比较向量时先按二维坐标把拼图左右切开，再分别和单图结果对齐。对每个位置逐分量相减，记录差值均方根超过 1e-6 的位置数。两轮 CPU FP32、PyTorch 2.15.0、5 线程下保存的[日志](measure.log)和 JSON 各自相同。不同实现可能有浮点差异。

## 复算服务首段延迟

```bash
python latency.py
python figures.py
```

[latency.py](latency.py) 只用标准库，读取[已有的 950DT 请求记录](https://github.com/AkiYangDev/sglang/tree/3e26bd81054323236e6b6e338527e3a35709b0bb/matched)。取默认调度、单并发、JPEG 的 single 和 large 两组正式请求。分别核对输入位置、16 个输出词元、零缓存命中和无失败，计算从发起 HTTP 请求到首个非空正文的中位数。结果见 [ttft.json](ttft.json)。该组输入与拼图实验不同。

[figures.py](figures.py) 从本实验布局与记录生成 SVG。[配图和源码红框截图](plates)所用代码来自 [SGLang 固定提交](https://github.com/sgl-project/sglang/tree/e0e9c60683fce2f05ad4154b60da2f8a552c710e/python/sglang/srt)。
