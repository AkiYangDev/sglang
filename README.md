# 视觉投影层与特征压缩

用浏览器打开 `interactive.html` 即可查看红圆图，不依赖网络。点选图块，查看 4 × 4 分组、16 项小计、投影后的第一个数以及它在语言模型中的位置。页面读取本次实测保存的数值，用线性关系演示指定分量加 1 后的变化。528、529、532 三个位置还在原模型的连接器上分别做了对照。

## 在 CPU 上运行

使用独立的 Python 3.12 环境。首次运行需要联网下载[固定版本的模型文件](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python connector.py
```

已有同版本快照可运行 `python connector.py --model-dir /path/to/model`。脚本默认写入 `results/`。记录使用 CPU、6 线程、torch 2.15.0+cpu、Transformers 4.57.3、FP32、评估模式、eager attention。不开图像额外分片和 KV 缓存。每次一张 512 × 512 图片，图片由脚本生成。

## 读实验结果

在 `connector.log` 末尾找 `group 36`。应看到编号从 528 开始，每四个编号向下换一排，最后一个是 627。该组落在输入第 41 行，第一个输出数约为 8.30926。其他软件版本、硬件和精度下末位可能有差异。

`evidence/connector.json` 的七条问答记录保留英文问题、提示长度、图像行位置、首个预测位置得分最高的词及编号、最高分、整张词表分数的最大绝对差。`normal` 是标准分组，`strip` 是故意按连续 16 块分组的对照。`changed` 为投影结果中有差异的行编号。`rb` 和 `br` 分别表示左红右蓝和左蓝右红，`spot` 在红圆中心加了一小块蓝色。没有把首词对照当作整句生成或基准评测。

`trace` 保存红圆实验的中间结果。

- `order` 按组记录 16 个图块编号。`positions` 给出每组在语言模型输入中的行号。编号都从 0 开始。
- `parts` 保存第一个输出分量的 16 项小计，每项是一个 768 维点积。`first_output` 来自实际 FP32 模块，`check_error` 比较全部 64 × 576 个分量和 FP64 复算值。
- `first_input` 给出每块送入连接器的第一个分量，`coefficients` 记录各组内位置这一分量到第一个输出的线性系数。`feature_tests` 保存只改一行特征后的实测增量。
- `pixel_changed`、`pixel_delta_l2` 分别记录蓝点图与红圆图相比，各阶段变化的行号和投影后每行的欧氏距离。`same_storage` 只比较重排前后两个张量的底层存储。
- `python figures.py` 和 `python explore.py` 读取 `evidence/`，分别生成五张 SVG 和一个交互页面。`plates/` 还包含位图和带阅读标注的 [GitHub 源码截图](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/idefics3/modeling_idefics3.py)。

