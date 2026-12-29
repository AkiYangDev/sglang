# 用一张圆形图读懂图文模型

这是一组独立的 CPU 教学实验。[SmolVLM-256M-Instruct 权重版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)固定。`walk.py` 生成测试图，运行五次独立问答，记录每次第一次前向的中间状态和实际生成的编号。权重不在本仓库。

## 运行

在 Python 3.12 的独立环境里安装 CPU 版 PyTorch 和依赖。首次运行需从 Hugging Face 读取约 513 MB 的模型文件。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python walk.py
```

已有同一版本的权重与处理器时，可用 `python walk.py --model-dir /path/to/model`。本次用的是本地快照，CPU、FP32、6 线程、eager attention、贪心解码。环境为 torch 2.15.0+cpu、torchvision 0.29.2、transformers 4.57.3、tokenizers 0.22.2、Pillow 11.3.0、NumPy 2.2.6。仅处理一张 512 × 512 输入，显式关闭图像分片。这里的 64 个图像位置针对这套配置。

## 读结果

- `evidence/` 保存本次三张原始测试图和 `trace.json`。`walk.log` 是脚本的标准输出。复跑写入 `results/`。
- A 和 B 是红圆，分别问颜色和形状。C、D 改用蓝圆。E 用红色长方形问形状。每条记录有提示、完整输入及输出编号、首轮各处形状、最后一个输入位置前五个分量和四个候选的首步原始分数。候选之外的词也参与选择。
- `AB`、`AC` 等记录逐元素比较后至少有一个数不同的行号，下标从零开始。`patch` 在视觉嵌入后，`vision` 在视觉编码器出口，`group` 在拼组后，`image` 是连接器的输出。`input`、`block1`、`final` 分别对应语言模型的输入、第一层输出和模型末尾归一化后的表示。没有保存完整权重或全部激活。不同软件环境的浮点细节可能不同。
- 两次运行的 JSON 在本机逐字节一致。用例用于理解一次计算的过程，不用于评价通用识图准确率。
- `plates/` 内的代码截图来自 [Transformers v4.57.3 的 modeling_idefics3.py](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/idefics3/modeling_idefics3.py)，红框为阅读标注。`python figures.py` 根据 `evidence/` 的记录生成四幅 SVG。
