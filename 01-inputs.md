# [设计文档 1/4] DeepSeek V4.1 在 Ascend 上的图像输入、分块拼接与 MoE 路由｜SGLang #59860

同一句“车是什么颜色？”，第一次附红车照片，第二次换成蓝车。服务要认出照片换了，模型又得知道两次放照片的地方都是图像位置。

调度器用一串占位编号区分红车和蓝车。模型用同一个图片标志识别哪些行属于图像。真正告诉模型车是什么颜色的，是视觉编码器算出的向量。

下面先看这三份数据放在哪里，再看照片如何变成 206 行。第 4 节把整张图的结果缩成 6 行，手算分两次读完它的过程。

[概念入门](00-introduction.md)　·　图像输入与拼接　·　[多图与多卡并行](02-parallel.md)　·　[融合与图回放](03-graphs.md)　·　[视觉算子与精度](04-kernels.md)

---

## 1　同一个图像位置，调度器和模型各自需要什么

调度器负责把请求排好、分批送给模型，还会检查开头有没有已经处理过的内容。这个从头连续相同的部分叫前缀。下面用 ID 表示编号，用向量表示一行数字。假设聊天模板整理后的输入是“请看 [图 A]，再看 [图 B]”。下面把完整图像段缩写成一格，实际每段会占很多行。

| 使用者 | 文本位置 | 图 A 所在位置 | 图 B 所在位置 |
| --- | --- | --- | --- |
| 请求调度、前缀匹配 | 词表 ID | 随图 A 变化的占位 ID | 随图 B 变化的占位 ID |
| 模型侧按 ID 判断位置 | 同一个词表 ID | `image_token_id` | `image_token_id` |
| 语言模型接收的向量 | 查词表得到 | A 的完整视觉段或当前切片 | B 的完整视觉段或当前切片 |

例如，调度器保留的是“请看、A、再看、B”。模型用来识别位置的编号可以简化成“请看、图片、再看、图片”。两处都叫“图片”，填进去的向量却分别来自 A 和 B。如果一开始就把调度器的 A 和 B 都改成“图片”，它就少了区分两张照片的依据。

上表把整段图片编号简写成 A 或 B。实际做前缀匹配时，[从图片身份生成的一组占位编号](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/req_types.py#L96-L104)会在图像段内循环填充。每个编号都大于或等于 1,000,000。206 表示这段有多长，不能用来判断是哪张图。进入模型时，NPU 路径用 `masked_fill` 创建模型侧编号，把达到 `MM_PAD_SHIFT_VALUE` 的图像占位编号换成配置里的 `image_token_id`，保留原输入。模型里另一个读取编号的模块 Engram 也靠这个标志识别图像位置。

这里容易混淆两类“键”。前缀匹配读的是序列里的占位编号。按图去重使用 `(item.cache_key, expected_token_count)`。即使两处期望的图像长度不同却碰巧拿到同一个图片键，本批也不会把它们当成一份可互换的结果。

## 2　照片送到卡上时，已经处理到哪一步

同一张图有时送来整幅像素，有时已经切成小块（patch），有时连像素值都换算好了。程序把这些排成多维数组的数据叫张量。

解码、缩放和归一化分属不同步骤。文件解码得到像素，缩放决定空间网格，归一化才把像素值转换到模型训练时使用的范围。决定在哪一步搬到卡上时，必须把“数据现在是什么”说清楚。

| 传给后续的对象 | 识别条件 | 卡上还要做什么 |
| --- | --- | --- |
| 原始 RGB 像素 | 带有 resize 计划，按高、宽、通道排列 | 按计划缩放、补边、切块，再归一化 |
| 已切好的字节 patch | 没有 resize 计划，数据类型为 uint8 | 只做归一化 |
| 已处理的浮点 patch | 没有 resize 计划，已经是浮点数 | 按视觉编码器要求的数值类型使用，避免二次归一化 |

**uint8 只说明每个数是 0 到 255 的整数。** 原始像素和已切块字节都可能是 uint8。若把第二类当成第一类再切一次，空间顺序就错了。若将已经归一化的浮点数再除一次，数值范围也会错。

<details>
<summary>解码和缩放细节 · 照片方向、CPU 与 NPU 分工、灰边的取值</summary>

### 2.1　哪些图片可以走较短的解码路径

普通 RGB 快照可以直接解码成按高、宽、颜色通道排列的连续数组（HWC）。JPEG 有需要旋转的 EXIF 方向、PNG 带方向元数据、动画、透明度或需要转换色彩模式时，交回共享加载器。PNG 的方向信息还可能出现在图像数据块之后，因此检查元数据不能读到第一个像素数据块就停。

PIL 是常用的 Python 图像处理库。预处理器一次最多组织四个条目并行准备。几项共享同一个延迟解码的 PIL 对象时，由同一工作线程处理这一组，避免多个线程同时触发同一对象的解码。

### 2.2　缩放放在哪里

自动后端能使用 Rust 扩展时，可以在主机端完成缩放与切块。设备缩放沿用已有的 `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU` 配置入口，显式 PIL 路径不选设备缩放。即便启用了设备路径，如果任一轴原长超过目标缩放长度的两倍，当前实现也会把这次缩放交回 CPU。大幅缩小时，直接传整幅源图的代价变高，双三次滤波需要的采样范围也会变宽。

FP32 和 BF16 是两种保存小数的格式，后者的可表示值更稀疏。补边的灰度字节是 127。实现先在 FP32 下算 `(x - 127.5) / 127.5`，再转 BF16。代入 127，得到约 −0.00392。写成先除后减，数学上等价，但接近零时浮点舍入可能不同。若大量边缘都是同一灰色，逐像素的小差异会反复出现。

</details>

## 3　一张照片变成 206 行

照片切成 34 排、每排 46 个小块。视觉编码器负责看懂这些小块之间的关系，常叫视觉塔（ViT）。对齐层再把结果变成语言模型能接收的宽度。下面把整张图在提示词中占的连续几行称作**图像段**。

![34×46 个 patch 按 3×3 合并为 12×16 个位置，再插入 12 个换行和首尾向量，得到 206 行。](plates/01a.png)

*左上角的红框里有 9 个小块，右下角的红框里只有 1 个原始小块，其余 8 格靠补齐。两处各占右图的 1 个内容位置。*

1. **切块。** 网格按从上到下、每行从左到右排列。每个小块内部按通道、高、宽排列。设小块边长为 P，单块包含 `3 × P × P` 个数。
2. **视觉投影。** 1,564 个小块各自产生一行特征。视觉塔由原有 ViT 结构派生，准备二维旋转位置表和注意力边界，随后逐层更新特征。单图的结束位置列表是 `[1564]`，各层可共用。
3. **空间合并。** 把 34 × 46 补到 36 × 48，再按不重叠的 3 × 3 窗口重排。设视觉宽度为 1,024，合并后一行含 9,216 个数，行数是 192。窗口内部顺序为“通道、窗口内纵向偏移、横向偏移”。
4. **对齐。** 两层线性映射中间经过 GELU，把每一行变到语言模型的隐藏宽度 D。这里特意保留了原先 `unfold(...).T` 的步长布局。在 Ascend 910C 上，若把数据复制成另一种连续排列，设备可能选择另一种投影实现。即使数值只在 BF16 舍入时有微小不同，也会影响逐元素对照。
5. **排版。** 每行 16 个内容向量后放一个换行向量，再在最前、最后各放一个边界向量。完整缓存对象的形状是 `[206, D]`。换行和边界用的是模型权重提供的向量。

[`_merge_vision_patches`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L139-L148) 和 [`pack_image_span`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L19-L30) 分别决定窗口内部顺序和最终序列顺序。即使最后的形状完全正确，调换这两处的任意两个轴也可能让图片内容错位。

## 4　一张图分两次读，第二次从哪里接上

语言模型第一次读提示词叫预填充（prefill）。提示词太长时，调度器可以分几次送入。分界线可能刚好落在图片中间。模型这次只读其中几行，视觉编码器仍可能已经看过整张照片。

为了能手算，下面把图像段缩小为 6 行。假设它在原提示词的下标 5 到 10，对应图内行号 0 到 5。调度器存储的图片区间两端都包含。做交集时统一换成左闭右开区间 `[5, 11)`。

下标从 0 开始。比如 `[3, 8)` 包含 3、4、5、6、7，右端的 8 留给下一块。用 A0 到 A5 代表六行图像向量，其余位置是文字。

```text
第一块 [3, 8)
提示词下标   3   4   5   6   7
内容        字  字  A0  A1  A2
块内下标     0   1   2   3   4

第二块 [8, 12)
提示词下标   8   9  10  11
内容        A3  A4  A5  字
块内下标     0   1   2   3
```

图像第一次出现的这块里，两行文字排在图片前面，A0 从块内下标 2 开始。下一块开头就是 A3。**图内的进度延续到 3，块内的写入位置重新从 0 开始。**

![图像分成两个切片，前一块内从偏移 2 写入，后一块内从偏移 0 写入。](plates/01b.png)

*沿 A2 和 A3 往下看。它们在图内是相邻的两行，分块后却分别写到第一块的末尾和第二块的开头。*

| 本次提示词区间 | 交集 | 从完整图中读取 | 写到本块 |
| --- | --- | --- | --- |
| `[0, 3)` | 空 | 无 | 保留文本 |
| `[3, 8)` | `[5, 8)` | 行 0、1、2 | 行 2、3、4 |
| `[8, 12)` | `[8, 11)` | 行 3、4、5 | 行 0、1、2 |

再考虑同一个批里，前面有一条纯文本请求，本次恰好处理 4 行。上表的 `[3, 8)` 这一块里，目标起点要从块内的 2 改成批内的 `4 + 2 = 6`。漏掉纯文本请求的长度，就会覆盖前一条请求的内容。

把这个例子推广到任意请求。设图像为 `[s, e)`，本次分块为 `[p, q)`，前面请求本次的总行数为 B。

```text
lo = max(s, p)
hi = min(e, q)
若 lo >= hi，当前分块不写这张图
否则从图内 lo - s 开始，向批内 B + lo - p 写入 hi - lo 行
```

实际实现复用调度器的交集计算和切片逻辑。NPU 侧用前缀和确定 B，再用 `narrow(...).copy_(...)` 写到连续目标范围。这个过程发生在上下文并行（CP）拆分输入之前，此时位置仍属于同一条完整序列。

## 5　同一张图出现两次，缓存里该存哪几行

假如把第一块用到的 A0、A1、A2 当成整张图缓存下来，下一块找得到 A，却拿不到 A3。为此，缓存按完整图像段保存，取用时才切片。

假设同一批顺序出现 A、B、A，三处分别需要 206、210、206 行，缓存为空。

这里的缓存存放已经对齐的图像向量。模型准备输入时会调用 SGLang 的 `mm_schedule`。这一步和调度请求时查语言模型的前缀缓存分开进行。

1. 先找与当前块相交的图像，检查跨块保留行和已缓存的图像。即便当前块只使用 A 的 3 行，`expected_token_count` 仍然是 206。
2. [查整图缓存](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/mm_schedule.py#L907-L933)时用图片键 `item.cache_key`，取回后再核对完整行数。若预期 206 行却取到 210 行，代码会丢弃不匹配的条目，重新编码。
3. 在本批待编码列表里，去重用的是 `(图片键, 完整行数)`。两次 A 都对应 206 行，所以只编码一次。回调收到 A、B 两项和长度列表 `[206, 210]`。
4. 在把新结果交给缓存之前，先核对返回数量及每张图的完整形状。假如 B 返回 `[210, 1]`，某些复制操作会把一列广播到全部隐藏维度，表面上复制成功，内容却完全错误。先验证整批的形状可以避免把 A 写入后才发现同批 B 有问题。
5. 组装本次请求时，按原始出现顺序取出切片。批内仍保留结果引用，即使全局缓存容量很小，在写入 B 时淘汰了 A，本批也能完成剩余的拼接。

快速路径有三种返回，调用方必须区分。`None` 说明布局需要通用装配器，例如预计算向量、非图片或多段偏移。`[]` 表示当前块没有任何可见的图片行，保留普通文本路径。非空列表则给出要写入的位置和向量。**图像已命中缓存且在本块可见，仍应返回要写入的行。**

这个过程还有一条容易漏测的路径。假如图像前半段在本块用过，下一块还没到，其他请求就把整图从缓存挤掉了，调度器可为当前请求保留尚未消费的行。它按请求身份区分这些数据。取消其中一条请求时，只释放对应的保留行。可以对照 [缓存淘汰后仍可读取剩余行的测试](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_inputs.py#L77-L111) 和 [取消请求只释放对应行的测试](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_inputs.py#L114-L131)。

## 6　填好向量之后，图像标志还会影响专家选择

混合专家模型（MoE）把一部分网络计算分给多个子网络，每个子网络称为一个专家。路由器先给专家打分，再决定选谁。这个模型对图像行和文本行使用不同的选专家偏置。忽略图像标志，视觉向量即使正确也可能被送往错误的专家。

举个只选择一个专家的简化例子。两位专家的原始分数为 0.51 和 0.49。文本偏置都为 0，选第一位。若图像偏置为 0 和 0.04，比较值变为 0.51 和 0.53，就会改选第二位。例子只解释选择顺序，实际激活、权重归一化和共享专家由实现负责。

- 本地先选专家再分发时，可以看本地预填充模式和是否有图像向量。
- 多卡协作时，每张卡上可以有一个进程。如果先把几个进程的数据收集到一起，本卡可能只有文字，收上来的行却包含图像。此时要参考全局执行模式，不能只看本卡。
- Ascend 的 DeepEP 路径在跨卡分发专家任务时传递这一选择标志。CUDA 和 ROCm 保持各自原来的路由决策。本次入口不会在普通 decode 或 target verify 重新准备图像。

本篇的基础实现让注意力组内每个进程在本地逐图编码。后两篇讨论的多卡分工、融合和执行图都可以关掉。

## 7　从错位现象查到具体步骤

| 现象 | 先对照什么 |
| --- | --- |
| 同尺寸换图，结果像上一张 | 原调度 ID 是否被提前改写，两图实际缓存键是否不同 |
| 单图正确，混合批出错 | 前面纯文本请求的长度、图像闭区间与分块开区间 |
| 横图正确，竖图错位 | 合并后的行列、换行个数、位置表方向 |
| 向量完全一致，答案不同 | 模型 ID、路由偏置、采样和后续语言模型执行路径 |

当前提交的 CPU 套件通过 217 项和 100 个子测试。Ascend 910C 与 950DT 各通过 6 项设备测试和 9 个子测试。重点可看 [`test_mixed_prefill_keeps_hash_ids_and_writes_only_the_visible_rows`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_inputs.py#L194-L219) 和 [`test_fixed_image_spans_validate_entire_batch_before_cache_admission`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_inputs.py#L180-L191)。

**历史性能对照。** 同一张 1000 × 667 JPEG，单卡（TP1）、CANN 9.3.0.P250，自动后端选中 Rust。关闭预处理缓存，每个计时请求从空图像 embedding 缓存开始。经过 24 种形状扫描后，每例预热 3 次、测 20 次。下表从图片字节算到完成图像段并同步，包含进程间的数据传递（IPC），止于语言模型预填充之前。

| P50，毫秒 | 主线 `a12d15efb3` | 基础适配 |
| --- | ---: | ---: |
| Ascend 910C | 90.02 | 70.77 |
| Ascend 950DT | 78.52 | 44.62 |

看 950DT 这一行，图片准备少用了 33.90 ms。语言模型还没有开始处理提示词，因此不能据此直接算出用户等到首个字的时间。

这组数据取自调度计数复用改动之前。当前提交重跑了正确性测试，未单独计量省掉两次计数能节约多少时间。早期三图颜色题在不同后端仍有错答，用它们单独归因到视觉编码或模型能力都缺少证据。

<details>
<summary>想一想 · 上一块写了 A0 到 A2。下一块前面还有一条长度为 4 的文本请求，A3 应写到哪里？</summary>

图内从下标 3 读。它在新块里排第一位，块内下标是 0。加上前面请求的 4 行，写到批内下标 4。

</details>

## 源码精读

[**SGLang #59860**](https://github.com/sgl-project/sglang/pull/59860)　·　[源码版本 `7c06e90c63`](https://github.com/sgl-project/sglang/commit/7c06e90c63902862e3e6826a4816632ead307cac)

这份实现可以单独使用。后两层另外提供并行、融合和录图。

### 从一份输入得到两套 ID

第 1 节里，调度器要区分 A、B，模型要认出两个图像位置。这里看返回给谁的那份编号发生了变化。

[vision_inputs.py 第 147–162 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L147-L162)

![GitHub 源码，红框圈出第 149 至 151 行。从一份输入得到两套 ID。](plates/code-1-vision_inputs-147.png)

- 第 149 至 151 行，比较操作产生逐位置的真假标志。`masked_fill` 返回新张量，只有标志为真的位置换成图片标识。原始 `input_ids` 仍然能用来查缓存。把调用写成带下划线的原地版本会破坏这个条件。
- 第 152 至 160 行传给装配器的是图片对象、历史前缀长度、本次新增长度和请求身份。前缀长度给出本次从哪里开始，新增长度给出要处理多远。`hidden_size` 用来核对每行宽度。
- 第 161 至 162 行是通用回退。通用装配仍拿原始编号，返回给语言模型的第一项却已经是 `model_ids`。这两个变量不能对调。

<details>
<summary>展开红框内的代码（第 149–151 行）</summary>

```python
model_ids = input_ids.masked_fill(
    input_ids >= MM_PAD_SHIFT_VALUE, model.config.image_token_id
)
```

</details>

### 把三行局部结果放回批内下标 6 到 8

回到第 4 节，前一条请求占 4 行，本块开头有两个字。图像的写入起点是 4 + 2 = 6，接下来只写 3 行。

[vision_inputs.py 第 161–171 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L161-L171)

![GitHub 源码，红框圈出第 165 至 169 行。把三行局部结果放回批内下标 6 到 8。](plates/code-1-vision_inputs-161.png)

- 第 165 至 167 行先让 `embeds` 保持空值。只有存在待写入的图像行，才提前查整批的词嵌入表。查表时使用有效的模型编号。
- 第 168 行的 `start` 已经包含其他请求的批内前缀。在上面的例子里它等于 6，`rows.shape[0]` 等于 3。
- 第 169 行，`narrow(0, 6, 3)` 返回从第 6 行起、长度为 3 的视图。第三个参数是长度。`copy_` 通过这个视图把结果写进原缓冲区，其余文字行保持不变。第 170 行把这份输入保存在当前批次上，供后续判断使用。

<details>
<summary>展开红框内的代码（第 165–169 行）</summary>

```python
embeds = None
if spans:
    embeds = model.get_input_embeddings()(model_ids)
    for start, rows in spans:
        embeds.narrow(0, start, rows.shape[0]).copy_(rows)
```

</details>

### 调度器已经算过的长度怎样传给 NPU

回到第 5 节的 A、B、A。去重后只算 A 和 B，但还要把每张图对应的完整行数传过去。

[mm_schedule.py 第 939–951 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/mm_schedule.py#L939-L951)

![GitHub 源码，红框圈出第 940 至 942 行。调度器已经算过的长度怎样传给 NPU。](plates/code-1-mm_schedule-939.png)

- 第 940 行固定待算键的次序。例如 `[(A, 206), (B, 210)]`。
- 第 941 行按这个次序取出图片对象。第 942 行从相同的键中取出 `[206, 210]`。这两份列表必须逐一对应。图像跨块时，不能把当前可见的 3 行当成完整长度。
- 第 944 至 949 行把它们交给默认分块函数或自定义回调。第 950 行再把每份结果和原键配对。因此回调先验证数量和宽度，再把整批返回给调度器。

<details>
<summary>展开红框内的代码（第 940–942 行）</summary>

```python
ordered_cache_keys = list(unique_misses.keys())
miss_items = [unique_misses[key][0] for key in ordered_cache_keys]
token_counts = [count for _, count in ordered_cache_keys]
```

</details>

## 源码阅读顺序

从 [`prepare_language_model_inputs`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/models/deepseek_v4.py#L5546-L5583) 看触发条件，进入 [`prepare_image_embeddings`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L147-L171) 看两份输出。想查缓存，跟到 [`_batch_encode_per_image_misses`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/mm_schedule.py#L863-L957)。想查像素，从 [`prepare_image_npu`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L161-L191) 和 [`normalize_patches`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L350-L354) 开始。想查专家选择，看 [`needs_vision_topk`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L19-L31) 和 [`vision_topk`](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/multimodal/dsv41/vl_routing.py#L22-L150)。

## 在对应提交上做一次小范围验证

在已经安装该版本 SGLang 和测试依赖的环境里，从 SGLang 仓库根目录运行。第一条检查混合批中调度 ID 保留、整张图跨块切片、缓存淘汰后剩余行可读。第二条需要可用的 Ascend 设备和匹配的 torch_npu、sgl-kernel-npu。

```bash
python3 -m pytest -q -rs test/registered/unit/npu/dsv4/test_dsv41_vision_inputs.py test/registered/unit/npu/dsv4/test_dsv41_vision_preprocess.py
python3 -m pytest -q -rs test/registered/npu/accuracy/test_npu_vision_blocks.py::TestNativeVision test/registered/unit/npu/moe/test_npu_topk.py::TestVisionTopk
```

先确认没有失败，再看 `-rs` 给出的跳过原因。上面的命令只运行相关测试子集，完整套件统计见前文。单进程的模拟通信测试也无法替代真实多卡联合执行。

## 下一步 · 把两张图交给多张卡

图像段的顺序已经确定。如果有四张卡都需要 A 和 B 的结果，能不能让两张卡各算一张？[多图与多卡并行](02-parallel.md) 从这份缺图列表开始。

---

[概念入门](00-introduction.md)　·　图像输入与拼接　·　[多图与多卡并行](02-parallel.md)　·　[融合与图回放](03-graphs.md)　·　[视觉算子与精度](04-kernels.md)
