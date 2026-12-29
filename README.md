# 语言模型如何利用图像信息生成回答

解压后用浏览器打开 [interactive.html](interactive.html)。上半部分逐步播放四条真实回答，下半部分展示替换 KV 或修改注意力范围后的第四步预测。所有数据已经嵌入，无需联网。

## 复现实验

使用 Python 3.12 独立环境。示例命令在本目录下运行。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python answer.py
```

首次使用会从 Hugging Face 读取 [SmolVLM-256M-Instruct 的固定版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。本地已有同版本快照时可用 `python answer.py --model-dir /path/to/snapshot`。模型权重不在本包里。脚本将结果写入 `results`，已保存的运行记录放在 [evidence](evidence)。

原实验用 PyTorch 2.15.0+cpu、Transformers 4.57.3、CPU FP32、5 线程、eager attention 和贪心解码。显式关闭图像分片，单张 512 × 512 图。换硬件和软件版本后，小分差的名次可能有变化。最后一个断言通过且结果文件生成，说明四条问答和六组双向比较均已完成。

## 核对结果

- [原始日志](evidence/run.log)中的 A、B 分别用红圆、蓝圆问颜色，C、D 依次用这两张图问形状。四次的正常回答均以 The object is 开头。词元解码时可能自带前导空格。
- [结果文件](evidence/results.json)里 `traces.A.steps[3]` 是红圆问颜色时的第四步。`top` 给出分数最高的四项，`candidates` 固定记录七个候选，`p` 的分母使用全部词表。`dot` 单独用 576 个分量重算前三个指定候选的分数。`generate_calls` 逐次记录标准生成接口输入的词元数及是否携带像素，`calls` 是展开生成循环时视觉编码器运行的步号。
- `heads` 对应输入 is 时的 30 层，各有 9 个注意力头。`image_mass` 是分到图像位置的权重之和，`value_image` 是图像部分对加权结果第一个分量的贡献，`value_all` 是全部位置加权后的同一分量。`comparisons.AB.attention_rms` 各列依次是当前查询、图像部分加权结果、全部位置加权结果在两次计算间的差值均方根。`hidden_rms` 依次为第 1 层到第 30 层的输入、最终归一化输出。
- `comparisons.AB.kv` 比较输入 is 之前各层缓存的 K、V。下标从零开始，图像位于 5 至 68。`trials` 的四项按原样、只替换图像、只替换其余、全部替换来运行。前一个字母指原请求，后一个指缓存来源。只换历史 K、V，不换当前输入或位置。交换操作都在独立的实验缓存上进行。
- `direct_off` 在所有层禁止当前 is 直接读图像位置。`blocked` 让图片后的每个位置都无法直接读图，使用相同的三个词元作为固定前缀，完整重算。比较的是下一步的分数，并不要求干预后的模型自然写出这三个词。脚本验证了图后全部禁读时，两种颜色在相同问题下的全词表分数逐项相同。
- [脚本](answer.py)还将逐步贪心输出同标准 generate 比对，用不复用缓存的整段计算核对第四步首选。复跑时可先把 `results` 与 `evidence` 分开比较。若要根据新结果生成图表，在副本里用新数据替换 evidence 中同名文件，再运行 `python figures.py` 和 `python explore.py`。前者输出 SVG，后者更新离线页面。

[图文入口与输出层](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/idefics3/modeling_idefics3.py)及[语言模型注意力](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/llama/modeling_llama.py)的截图取自 GitHub 源码页。DeepSeek-V4.1-Flash-1214 部分只对照官方实现。
