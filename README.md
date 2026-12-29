# 多模态推理基础实验

每篇文章链接到当时的材料版本。解压后在本目录运行。图片保存在 plates，JSON 和日志是已保存的结果，公开模型权重不随包分发。

## 1　排查图块顺序

使用 Python 3.12、PyTorch CPU、Pillow 和 NumPy。首次运行会按 [manifest.json](manifest.json) 读取官方 DeepSeek-V4.1-Flash-1214 与 SGLang 固定版本的公开源码，校验 SHA-256 后加载。请先审阅脚本和依赖。无需下载模型权重。

```bash
python -m pip install torch Pillow numpy
python layout.py
```

对照 [layout.json](layout.json)。small 依次是原矩阵、转置、带偏移裁剪、隔列取数、隔列展平、转置后重排和显式连续化。real 依次是归一化后的 CHW、拆维、换轴、合并图块、展平。shared 以各组的原张量为基准，flat_shares_patches 单独对比最后两个张量。实际图像为固定随机种子的 RGB 图，所有图块都与 SGLang 的 PIL 路径逐项比较。不同软件版本和设备可能选择不同内部布局。

## 2　矩阵乘法

在本目录运行 `python matmul.py`，只用标准库。它读取 [shapes.json](shapes.json) 中第一张图的 163 条调用记录，逐层核对形状，再打印 [matmul.txt](matmul.txt) 中的计算结果。形状记录来自 [1214 真实视觉前向](https://github.com/AkiYangDev/sglang/blob/7d1b0a1bf62b6573b82fe4b41a0155bc80f6c799/measure.py)，保存的是左右图和拼图三次输入。FLOPs 按乘加计两次，字节数为每个矩阵各读写一次、BF16、不含偏置的说明性估算。

## 3　计算与访存

解压[原始记录](https://raw.githubusercontent.com/AkiYangDev/sglang/76854cf500dfb95d1d5255a5983848b7d3ee4ff1/vision-profile-sample.zip) 后，运行 `python intensity.py vision-profile`，核对 [intensity.txt](intensity.txt)。再运行 `python vision-profile/check.py` 复核六个窗口和同流分组。只用标准库。

## 4　并行分工

安装与第 1 篇相同的依赖，运行 `python parallel.py`。固定源码按清单校验后提取分配和重组函数。CPU 串行模拟两个进程，以编号替代真实视觉向量。第一次调用只保存第一块缓冲区，第二次拼接并校验。输出见 [parallel.txt](parallel.txt)。

## 5　数值精度

按第 1 篇准备好依赖后，运行 `python precision.py` 检查全部 256 个值。可选的 `python precision.py --weights` 还会从官方模型仓库第 1 个分片按范围读取约 148 MB 的视觉权重，检查本地摘要后用其中的图块投影做对照。需要网络支持 HTTP Range。参考 [precision.txt](precision.txt)。
