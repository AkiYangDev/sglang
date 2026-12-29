# 从像素到视觉向量

解压后用浏览器直接打开 `interactive.html`。选甲，再点“红白互换”。第 0 个分量从 −0.303550 变为约 −0.248435。选乙，会重新载入第 202 块原始像素。再点“红白互换”，第 0 个分量会变为约 −0.353232。交互页用前四个真实卷积核在浏览器中重算，未加入整张图的位置向量。改动像素后可以继续切换分量。

## 用训练权重复算

在单独的 Python 3.12 环境运行。脚本会生成原图、截取左右两块，执行预处理和视觉嵌入层，并做独立的矩阵乘法和改点验证。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python patch.py
```

首次运行需要联网读取 [SmolVLM-256M-Instruct 固定快照](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。也可以用 `python patch.py --model-dir /path/to/model` 加载已有同版快照。默认生成结果到 `results/`，可用 `--out` 指定其他目录。`patch.log` 与 `evidence/` 保留本次运行记录。

本次使用 CPU 4 线程，PyTorch 2.15.0+cpu、Transformers 4.57.3、Pillow 11.3.0，FP32 评估模式，复算用 FP64。原始输入为 512 × 512 RGB 图像，最长边固定为 512，关闭额外图像分片。对输入像素和通道值的逐项相等断言是针对这里生成的纯红、纯白图片。换图片或模型需要相应调整。

## 记录与坐标

- `evidence/red.png` 是未标注原图。第 202 块和第 213 块分别保存在 `tile-202.png` 与 `tile-213.png`。图像库的 `xy` 坐标顺序是列、行。左上角为原点，编号从 0 开始。
- `patch.json` 的 `pair` 记录原图裁剪框、像素、实际卷积输出、独立复算值、第一分量各通道小计、位置编号和通道错排时的前四个数。`box` 的右、下边界不包含在裁剪区内。
- `edits` 以块内的“行,列”为键。`delta` 和 `predicted` 记录前四个分量的变化，`max_error` 比较全部 768 个分量。每次修改一个红点，其他像素从原图重新取。`same_content` 对比第 202 块原地镜像后与第 213 块的向量。
- `wrong_rows` 记录只让输入改用 RGB 交错排列、卷积核仍按通道排列时的差异行。`order_error` 对照输入和权重同时调整后的结果。`weight` 和 `bias` 是以上模型前四个输出通道的教学用数据，来源见上面的模型链接。这里没有打包完整模型。
- `python figures.py` 和 `python explore.py` 从已保存的 `evidence/` 生成 SVG 和交互页面。`plates/` 还包含 PNG 和 [Transformers](https://github.com/huggingface/transformers/tree/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/idefics3) 源码截图，红框为阅读标注。

