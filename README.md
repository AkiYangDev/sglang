# 多模态架构的输入与输出位置对照

打开 `interactive.html` 即可离线查看 9 组对照。图中一格是一行。蓝色表示同一模型的两次输入在这个位置至少有一个分量不同。各组模型大小、结构、词表和权重都不同，只能比较计算路径。小配置没有语义问答能力。

## 运行

使用独立的 Python 3.12 环境，进入脚本目录。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 Pillow==11.3.0 numpy==2.2.6 jinja2
python routes.py --tiny-only
```

最后一步会构造四种小配置，跳过预训练模型。要加上 SmolVLM，运行 `python routes.py`。首次需要联网读取[固定的模型快照](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。也可执行 `python routes.py --model-dir /path/to/model`。默认写入 `results/`，使用 `--out` 可以指定其他目录。已保存的结果位于 `evidence/`。

本次在 CPU 上运行，4 个线程，Python 3.12、torch 2.15.0+cpu、Transformers 4.57.3、Pillow 11.3.0，评估模式，关闭 KV 缓存。两轮完整运行输出的 JSON 相同，仅小模型模式的结果也逐项一致。其他环境下，浮点数、随机初始化和部分精确比较可能变化。

## 读记录

`routes.log` 每个形状之后的斜线右侧是有变化的行数。`evidence/routes.json` 中 `changed` 为这些行的编号，起点是 0。各次小模型实验都重新设种子 42。两张 512 × 512 图在脚本里生成，小配置中缩放到 32 × 32，统一映射到 −1 至 1，普通输入编号固定为 10 到 15。这些编号只用来验证信息传递。小配置的维度、门控值、输入和掩码均为教学设置。

- `SmolVLM` 使用训练权重、原尺寸、无额外图像分片、FP32、eager attention。对比红圆问颜色、蓝圆问颜色、红圆问形状。`vs_red_color` 是相对第一个请求的差异。每次核对了语言模型输入中的图像行与连接器输出。记录的词是首个预测位置得分最高的 token。
- `OPT` 和 `T5` 都通过 Blip2ForConditionalGeneration 构造，视觉侧 16 个图块加一个额外位置。手动给 4 个查询向量随机初始值。`source` 是 T5 输入编码结果，`answer_in` 取自单个起始编号的嵌入，`answer_out` 是解码器结果。
- `Mllama` 的三层依次是自注意力、交叉注意力和自注意力。`initial` 保留初始化的门控，`open` 只把交叉注意力分支的门控参数设为 1。`second_off` 和 `second_on` 都固定第一张红圆，只换第二张。每个文字位置都能读取第一张，第二张分别禁止和允许读取。两次观测的 K、V 均合并了图片维，第二张对应第 17 至 33 行。脚本断言仅这些行变化，并检查交叉层输出变化范围。
- `all_zero` 单独记录整行遮蔽的边界情况。按该版本 [掩码生成](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/mllama/modeling_mllama.py#L59-L73)和[门控实现](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/mllama/modeling_mllama.py#L703-L721)，本设置下不能用全零掩码代替关闭门控。
- `Chameleon` 用 64 项随机码本和自建映射，把图像码映射为 32 到 95 范围的词表编号。`ids` 是映射后的编号，脚本确认第一层对应的输入行等于对这些编号执行嵌入查表的结果。
- `python figures.py` 和 `python explore.py` 从完整的 `evidence/` 重新生成五张 SVG 和交互页。`plates/` 内保留位图和 [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models) 源码截图，红框是阅读标注。
