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

在本目录运行 `python matmul.py`，只用标准库。它读取 [shapes.json](shapes.json) 中第一张图的 163 条调用记录，逐层核对形状，再打印 [matmul.txt](matmul.txt) 中的计算结果。脚本还会核对两次单图与一次横向拼图的算量差异。形状记录来自 [1214 真实视觉前向](https://github.com/AkiYangDev/sglang/blob/7d1b0a1bf62b6573b82fe4b41a0155bc80f6c799/measure.py)，保存的是左右图和拼图三次输入。FLOPs 按乘加计两次，字节数为每个矩阵各读写一次、BF16、不含偏置的说明性估算。

## 3　计算与访存

解压[原始记录](https://raw.githubusercontent.com/AkiYangDev/sglang/76854cf500dfb95d1d5255a5983848b7d3ee4ff1/vision-profile-sample.zip) 后，运行 `python intensity.py vision-profile`，核对 [intensity.txt](intensity.txt)。再运行 `python vision-profile/check.py` 复核六个窗口和同流分组。新脚本在六个窗口只统计各 64 组更新，原始 check.py 按名称汇总含一次额外均值。只用标准库。

## 4　并行分工

安装与第 1 篇相同的依赖，运行 `python parallel.py`。固定源码按清单校验后提取分配和重组函数。CPU 串行模拟两个进程，以编号替代真实视觉向量。第一次调用只保存第一块缓冲区，第二次拼接并校验。输出见 [parallel.txt](parallel.txt)。

## 5　数值精度

按第 1 篇准备好依赖后，运行 `python precision.py` 检查全部 256 个值。可选的 `python precision.py --weights` 还会从官方模型仓库第 1 个分片按范围读取约 148 MB 的视觉权重，检查本地摘要后用其中的图块投影做对照。需要网络支持 HTTP Range。参考 [precision.txt](precision.txt)。

## 6　模型适配

- `python spans.py` 对照两个不等长的图像区间与中间文本的位置，见 [spans.txt](spans.txt)。`adapter.py` 会以同样的输入核对实际的处理器函数。

- `python colors.py` 用标准库加载三份固定 PNG，重建正反两组请求，和 [原始记录](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-check.jsonl#L6-L7) 的 SHA-256 对照。`color-checks.json` 仅摘录这两条。只有显式加 `--send` 才会向本机 30481 端口发送请求。`--single --send` 发送单张红图。
- `python adapter.py` 使用第 1 篇依赖，提取固定版本配置、处理器选择和非缓存 PIL 分支的函数。自建单条映射，模拟已分词输入、图片加载、跨进程传输和数据容器。核对占位符数量、图块、网格和区间。这里没有启动整套运行时或校验聊天模板。
- 如果需要验证视觉向量，先运行 `python ranges.py` 获取 34 份视觉张量与特殊位置向量的字节范围，需数 GB 缓存和支持 HTTP Range 的网络。随后运行 `python adapter.py --vision`，建议至少 8 GB 可用内存。在 CPU 上用原始 BF16 权重扩为 FP32 执行官方 ViT 和 Aligner，把同一份特征交给两套拼接逻辑，再验证反序。未运行语言模型。详见 [记录](adapter.txt)。

示例按固定版本及命令运行。下载源码后先核对 manifest，阅读依赖再执行。截图中红框是讲解标注，历史采集的输入和计时口径见各篇正文。

## 7　变长序列与批处理

在本目录运行 `python varlen.py`，只依赖 PyTorch，见 [小例子的输出](varlen.txt)。复现 1214 第一层第 0 个注意力头的实验，按第 1 篇准备依赖，运行 `python varlen_1214.py`。脚本根据 manifest.json 校验并加载参考实现，按范围获取公开检查点第 1、3 个权重文件中的视觉部分，首次需联网并支持 HTTP Range。参考结果见 [逐图最大绝对差](varlen_1214.txt)。两项实验均为 CPU 上的正确性验证。三张图片在内存中生成。`segmented` 用 Python 循环模拟区间语义，未调用 GPU 或 NPU 变长内核。

## 8　FlashAttention

- `python flash_row.py` 只用标准库，复算一行 Softmax，核对 [flash_row.txt](flash_row.txt)。
- `python flash_1214.py` 使用第 7 篇相同的输入和权重。脚本对照两种累加顺序和两种分块大小，检查最后一个不完整的块。结果见 [flash_1214.txt](flash_1214.txt)。CPU 计算只验证数值关系，没有执行设备融合内核。
- `python flash_trace.py vision-profile-sample.zip` 读取第 3 篇的[历史采集包](https://raw.githubusercontent.com/AkiYangDev/sglang/76854cf500dfb95d1d5255a5983848b7d3ee4ff1/vision-profile-sample.zip)，直接读取压缩包即可。对应 [flash_trace.txt](flash_trace.txt)。

## 9　Attention Mask

- `python mask_rows.py` 只依赖 PyTorch，在 CPU 上以 FP64 对比同图、同请求、带前缀的分块和单步解码。用全零 Q、K 让输出等于可见列的算术平均，脚本还会检查改变未来值和相邻请求是否影响当前行。见 [运行结果](mask_rows.txt)。
- `python mask_1214.py` 按第 1 篇准备依赖，首次运行需联网拉取 [固定版本](manifest.json) 的源码并校验摘要。脚本使用两张随包 PNG 和 SGLang 的图像处理函数，从官方推理代码中单独提取滑窗索引函数，逐行核对 369 行及下一步的环形槽号。见 [运行结果](mask_1214.txt)。没有执行压缩分支、整模推理或设备内核。


## 10　异步执行与同步开销

运行 `python async_trace.py vision-profile-sample.zip`，采集包见第 8 篇。标准库脚本只统计摘录保留的记录，输出见 [async_trace.txt](async_trace.txt)。

## 11　算子融合

`python fusion.py` 按第 1 篇准备依赖。`first_block.py` 读取并校验第 1、3 个分片里的视觉数据，首次需网络及 HTTP Range。输出见 [fusion.txt](fusion.txt)。脚本模拟分块和舍入，不对设备加速作预测。

## 12　多模态核心数据结构

`python rows97.py` 复用第 6 篇的处理器验证环境，并读取固定提交的 mm_schedule.py，核对双图区间、切片和截断缓冲区。结果见 [rows97.txt](rows97.txt)。

## 13　集合通信

`python collectives.py` 使用 PyTorch CPU 和 Gloo 启动两个本地进程，实测四种通信和不等长分发，输出见 [collectives.txt](collectives.txt)。

## 14　量化技术

`python quant_vision.py` 使用第 11 篇的权重和依赖，需要支持 torch.float8_e4m3fn 的 PyTorch。伪量化核对单个视觉投影的输出，见 [quant_vision.txt](quant_vision.txt)。

## 15　内存分配与复用

运行 `python reuse.py`。CPU 张量检查共享存储，固定内存池用独立的小模型示意，不模拟具体设备分配器，见 [reuse.txt](reuse.txt)。

## 16　权重加载与参数映射

`python mapping.py` 按第 11 篇准备依赖。另读取第 3 个分片的原始头部及固定 SGLang 名称映射文件，校验来源摘要。分片投影在 CPU 本地模拟，见 [mapping.txt](mapping.txt)。
