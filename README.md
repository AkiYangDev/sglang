# Vision Transformer 单图块实验

在同一套预训练权重上独立处理三张图。主实验只将一张红圆图中坐标 [256, 272) × [256, 272) 的区域从红色改成蓝色，观察 0 号图块。全蓝圆用于与[上一篇的五组问答](https://github.com/AkiYangDev/sglang/issues/77)交叉核对。

## 在 CPU 上运行

使用独立的 Python 3.12 环境，解压后进入 `vit.py` 所在的目录。首次运行需要联网读取约 513 MB 权重。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python vit.py
```

脚本默认使用[固定模型快照](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。如已下载，可用 `python vit.py --model-dir /path/to/model`。历史记录存放在 `evidence/`，重新运行默认写入 `results/`。运行记录见 `vit.log`。

本次运行使用本地快照、CPU 6 线程、FP32、eager attention、eval 模式、单张 512 × 512、无额外图像分片。Python 3.12、torch 2.15.0+cpu、torchvision 0.29.2、Transformers 4.57.3、NumPy 2.2.6、Pillow 11.3.0。实际只执行视觉编码器和前两层的单独复算。不同版本、后端可能出现浮点差异。

## 对照记录

- `red.png` 为原图，`spot.png` 改一个图块，`blue.png` 改整个圆。程序自行生成原始输入图。
- `vit.json` 中的 `red`、`spot`、`blue` 各有两类数据。`samples` 取图块 0、1、2、528 各自的前四个分量，位置编号只有一个分量。`heads` 按头号 0 至 11 排列，记录第 0 块对 528 的缩放后分数、Softmax 权重、528 的 V 首分量、第 0 块加权输出的首分量。它们用捕获的 FP32 Q/K/V 在 FP64 下复算，和真正的拼头输出比较全部 768 个分量。
- `vs_spot` 和 `vs_blue` 对应与原图逐层比较。`changed_ids` 是至少一位不同的全部行号，`corner_max` 是第 0 行所有分量的最大绝对差。`patch` 在卷积后，`input` 在加位置后，`joined` 在拼头后且输出投影前，`attention` 在输出投影后，`residual1` 在第一次残差相加后，`block1` 在第二次相加后。
- `normal`、`blocked`、`isolated` 比较红圆和只改一格的图。前两层使用相同的掩码，每次都对两张图片施加相同的规则。`normal` 与完整视觉路径的前两层输出逐值核对。`blocked` 仅屏蔽查询 0 读取键 528。`isolated` 禁止除 528 自己以外的所有查询读取键 528。掩码会广播到全部注意力头。后两项只在对照实验里使用。
- `plates/` 含教学图和 [GitHub 源码](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/idefics3/modeling_idefics3.py)截图，红框为阅读标注。`python figures.py` 从 `evidence/` 复建四张 SVG。示意路径未用于归因单个注意力头或中间位置。

两次实验在本机产生相同的 JSON。样本用来核对计算和信息路径，未测试整模问答、吞吐或准确率。
