# 视觉注意力实验

直接打开 `interactive.html` 可以离线切换两个查询位置和 12 个注意力头。两幅图各有自己的线性色标。显示的数据来自 `evidence/attention.json`，保留 9 位有效数字。原始图片是未加标记的 `evidence/red.png`。

## 复算

在独立的 Python 3.12 环境中运行，首次需联网下载 [SmolVLM-256M-Instruct 固定版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) 的模型文件。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python attention.py
```

已有完整快照可运行 `python attention.py --model-dir /path/to/model`。默认输出到 `results/`。本次使用 CPU 6 线程，torch 2.15.0+cpu、Transformers 4.57.3、FP32、eval、eager attention、不额外切图。`attention.log` 记录运行结果。执行视觉编码器，未做文本生成。

## 核对数据

- JSON 中 `0`、`528` 对应左上角和圆心附近发起的读取。数组下标是头编号。`score`、`weight`、`distance`、`effect` 的下标是被读图块编号。依次记录缩放分数、归一化权重、V 与头输出的欧氏距离、移除该项重做归一化后的输出变化量。`out` 是该头本来的 64 个输出分量。
- `weight_peaks` 和 `effect_peaks` 包括所有并列位置。`bright` 和 `largest` 仅保留各自第一项。`ratio` 用后一个位置的变化量除以前一个位置的变化量。`error` 是用 FP64 重建输出与模型 FP32 拼头结果的最大绝对差。
- `control` 包含查询 0、头 0 的 Q，选定位置的 K、V，位置表编号，原模块分别屏蔽 3 和 26 的结果，以及令两行输入相同后的权重。探针读到的头输出均在输出投影之前。
- 每一行都用 FP64 逐项排除候选，直接重算 Softmax 和加权平均，与距离公式交叉核对。两个重点位置还用 FP32 在真实注意力模块中加掩码重跑。只改选中头的一个查询和一个键之间的连接。原始输入、其他头和其他查询均未改动。
- `python figures.py` 和 `python explore.py` 从 `evidence/` 分别生成 5 张 SVG 和独立的交互页面。`plates/` 还保留了位图和 [Transformers](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/idefics3/modeling_idefics3.py) 源码截图，红框为阅读标记。

网格坐标从 0 开始。复算开头的中心区域占比可在脚本目录运行下面的 Python 代码。

```python
import json
from pathlib import Path

data = json.loads(Path("evidence/attention.json").read_text())
for query in ("0", "528"):
    weights = data[query][0]["weight"]
    total = sum(weights[y * 32 + x] for y in range(12, 20) for x in range(12, 20))
    print(query, f"{total:.6%}")
```
