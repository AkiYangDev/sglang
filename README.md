# 多模态推理基础实验

每篇文章链接到当时的材料版本。解压后在本目录运行。图片保存在 plates，JSON 和日志是已保存的结果，公开模型权重不随包分发。

## 1　排查图块顺序

使用 Python 3.12、PyTorch CPU、Pillow 和 NumPy。首次运行会按 [manifest.json](manifest.json) 读取官方 DeepSeek-V4.1-Flash-1214 与 SGLang 固定版本的公开源码，校验 SHA-256 后加载。请先审阅脚本和依赖。无需下载模型权重。

```bash
python -m pip install torch Pillow numpy
python layout.py
```

对照 [layout.json](layout.json)。small 依次是原矩阵、转置、带偏移裁剪、隔列取数、隔列展平、转置后重排和显式连续化。real 依次是归一化后的 CHW、拆维、换轴、合并图块、展平。shared 以各组的原张量为基准，flat_shares_patches 单独对比最后两个张量。实际图像为固定随机种子的 RGB 图，所有图块都与 SGLang 的 PIL 路径逐项比较。不同软件版本和设备可能选择不同内部布局。
