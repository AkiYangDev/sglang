# [设计文档 3/4] DeepSeek V4.1 视觉算子融合、NPU 录图与回放｜SGLang #62103

连续发来 80 张不同的照片，其中 **56 张复用了已有的执行图**。这里回放的是推理芯片（NPU）要做的一串运算，每次读入的仍是新照片。

这里容易把三件事混在一起。

| 做法 | 改变了什么 | 换成同尺寸的蓝车照片后 |
| --- | --- | --- |
| 缓存红车的图像向量 | 上次计算的结果 | 蓝车不能用这份结果 |
| 算子融合 | 把相邻小步骤写进同一个设备程序 | 蓝车也能少做几次中间读写 |
| 录图和回放 | 记录运算顺序、依赖和要用的内存 | 布局兼容时，写入蓝车数据，重新执行整段运算 |

下面的“图片”指照片，“执行图”指一份计算记录。先数清 56 次是怎么来的，再看什么条件下值得录图。

[概念入门](00-introduction.md)　·　[图像输入与拼接](01-inputs.md)　·　[多图与多卡并行](02-parallel.md)　·　融合与图回放　·　[视觉算子与精度](04-kernels.md)

---

## 1　80 张新照片，56 次复用

普通执行（eager）时，程序每次逐步提交算子。捕获（capture）时，框架在固定的输入和工作缓冲区上记录操作和依赖。回放（replay）时，把新数据放进约定的位置，再执行已经记录好的工作。

**先看一个进程。** 在 Ascend 950DT 的一次历史整模回归中，80 张不同的 700 × 700 照片分给了 8 个工作进程，每个进程处理 10 张。每张照片都切成 50 × 50 个小块（patch）。这个部署让各进程在本地执行视觉计算，各自记录执行图。

| 一个进程收到的照片 | 做的事 | 八个进程合计 |
| --- | --- | ---: |
| 第 1、2 张 | 先普通执行两次，观察这种布局是否重复出现 | 16 次预热 |
| 第 3 张 | 记录运算并首次执行 | 8 次首次执行 |
| 第 4 到 10 张 | 写入新照片的数据，按已有记录执行 | 56 次复用 |

按请求数算，16 次预热、8 次首次执行、56 次复用，合计 80 次。按函数调用数算，[刚录好图也会调用一次 `replay()`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L319-L338)，所以这组数据对应 **64 次视觉回放调用**。测试统计复用时扣除了 8 次首次执行，得到 56。另一个计数来自语言模型，80 个请求命中的前缀 token 数都是 0。

**再换一种分工。** 一张大图交给几张卡一起算，叫分片。下图第一行是刚才的本地执行。第二行换成 950DT 分片，依然预热两次。第三行是 Ascend 910C 分片，前六次都在预热，到第七次才尝试捕获。

![本地和 950DT 分片先预热两次。910C 分片预热六次，第七次捕获。](plates/03a.png)

*空心圆是预热，菱形是捕获当次，实心圆是后续回放。横轴数的是调用次数，点间的距离不表示耗时。*

这张图假设缓存有空位、每次都是兼容布局，而且每张图都确实进入视觉计算。连续收到九次完全相同的图片，如果后八次直接取到了图像向量，负责把照片变成向量的视觉编码器（视觉塔）可能只执行过一次。

- **本地路径**以 patch 为静态输入，捕获塔内的 `_run_blocks`。主机侧解码、缓存查询、后续对齐和图像段拼装不在这段图里。
- **融合分片路径**先做 patch 投影，同时等待各卡的分片计划核对。确认一致后，以投影后的特征作为静态输入，捕获融合视觉块及该路径里的通信。
- **一次计划里切两张图**时，按顺序执行两次分片任务，这个实现不给它们申请分片图槽位。只有一份分片布局且融合可用，才会进一步考虑分片图。

在 Ascend 910C 的分片路径上预热更久，是为了让短暂出现的布局少占用集体通信图的槽位。它是有代价的策略选择。启动时第一批请求的延迟、能接受的常驻内存和实际形状分布，会影响哪种配置更合适。

## 2　同样多的小块，有时能共用记录，有时不能

![同样是下标 34，横图对应第 0 行第 34 列，竖图对应第 1 行第 0 列。](plates/03b.png)

*两个红点都标出下标 34 的小块。每行放 46 块时，它还在第 0 行。每行只放 34 块时，它恰好是第 1 行的第一块。总数相同，位置表却要更新。*

执行图把输入和输出的位置固定了。程序要先判断已有记录是否适用，再把这次的数据放到对应位置。用来查找记录的那组条件叫缓存键。

**例一，同尺寸换照片。** 都是 34 × 46，位置表可以不换。每次回放前都要复制这次的新输入。若把旧的像素也复用，第二张图会继承第一张的内容。

**例二，横图换竖图。** 34 × 46 和 46 × 34 都有 1,564 个 patch。若其他条件一致，本地执行图可以共用。二维坐标变了，要把新网格的 cos、sin（描述各位置旋转角度的余弦和正弦值）复制到图绑定的位置表缓冲区。对齐阶段仍按真实高宽拼装，所以最终图像段可以分别为 206 和 210 行。

**例三，打包的总行数相同。** 简化成两组长度 `[4, 6]` 和 `[5, 5]`。总数都是 10，第一组的注意力边界为 `[4, 10]`，第二组是 `[5, 10]`。若共用前者的边界，第 5 行就会归错图。因此本地缓存键包含设备、数据类型、完整张量形状、执行流和**逐图长度序列**。

执行流是设备上按顺序排队的一串任务。分片图的键包含设备通信组、组内进程编号 rank、设备、执行流和分片长度序列。相同张量大小落在另一条执行流或另一个通信组上，也不能直接拿来回放。

### 最后一次复制，保护上一张照片的结果

假设第一次回放把红车结果写入缓冲区 Y，缓存只记了一个指向 Y 的引用。第二次蓝车回放又往 Y 写，即使缓存键完全正确，随后读取红车也可能拿到蓝车。返回 `entry.output.clone()` 之后，调用方拿到独立的结果，Y 可以继续给下一次回放使用。这次复制保护的是结果的生命周期。

## 3　一张卡清空了记录，四张卡如何重新同步

假设四卡协作。rank 1 清空了自己的分片图，其他三张卡还保留着。单看本地状态，三张卡都想直接回放。若回放里包含需要所有卡一起参与的数据交换（HCCL 集合通信），某个进程单独改变执行次序可能让整组卡住。

先看四张卡打算怎样分工，再看每张卡是否准备好了。把第一件事编码成一段简短的数据，称为布局摘要。**布局必须一致，执行动作允许向更保守的方向调整。**

1. 摘要编码待算图列表、分片布局、原生不等长收集能力、头交换方式和是否融合。摘要不一致，就走本地可完成的路径。
2. 摘要相同，再比较单独附加的动作字节。普通执行为 0，捕获为 1，回放为 2。取组内最小值。
3. 对于已有旧图、但这次需要共同捕获的进程，先等旧执行结束，再移除旧条目，重新捕获。避免仍有异步任务引用已回收的缓冲区。

| 四个进程的动作提议 | 全组选择 | 原因 |
| --- | --- | --- |
| 2、0、2、2 | 普通执行 | 一张卡还在预热 |
| 2、1、2、2 | 一起捕获 | 一张卡准备好了，但缺少可回放条目 |
| 2、2、2、2 | 一起回放 | 所有卡已就绪 |

动作不能直接混进布局摘要。否则“可以一起重录”的情况也会被判成布局冲突，始终没有机会恢复分片回放。

<details>
<summary>多卡通信细节 · 按头交换和不等长收集</summary>

### 两种设备怎样减少交换时的搬运

910C 的一种做法是把 Q、K、V 从“每卡一部分位置、保留所有头”排成“每卡一部分头、保留所有位置”。假设四卡、16 个头，交换后每卡处理 4 个头，每个头都能看到完整序列。注意力完成后，再把上下文送回负责对应行的卡。这个步骤需要两次交换及数据重排。TP2 不选择这条头交换路径。是否可用还取决于通信接口和头数能否整除。

950DT 在有分片图计划且底层接口可用时，允许使用原生不等长 AllGather，直接读出各卡拥有的行。短时普通执行仍可走 all-to-all，避免把首次启用另一种通信的开销带给低复用请求。代码见 [`_uneven_gather`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L206-L214) 和 [`_head_exchange`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L218-L226)。

</details>

## 4　缓存满了，哪些执行图可以保留

假设一份缓存只能放两份执行图，A、B 已经占满。遇到新布局 C，仍可用普通方式算出正确结果。是否值得为了 C 丢掉 A，要看 A 多久没用、C 又出现了多少次。

本地图和分片图共用一个总容量。本地单次录图的 patch 行数上限在 Ascend 910C 为 3,072，在 950DT 为 4,096。超过本地门槛仍可普通执行，是否走分片另行判断。没有槽位时，本地新布局继续普通执行。

分片图替换更谨慎。当前只有 910C 的特定多卡分片路径会考虑替换。TP2、缓存里没有分片图或不支持替换的设备，满额后不主动驱逐旧图。允许替换的情况下，普通新候选需要积累 128 次记录，较小的按头切分候选需要 32 次。被替换条目还必须属于相同通信组、rank、设备和流，且本次分片计划执行前的计数与旧条目上次使用时的计数至少相差 128。只有进入[分片计划的 `run`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L105-L114) 才给这份计数加一。期间即使来了 1,000 次纯文本请求，也不会把旧图推到可替换状态。

即使图缓存关闭，普通执行的位置表也有上限。当前最多保存 8 份且合计不超过 16,384 个 patch 行。开启后，[普通位置表与本地图的位置表共用预算](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L172-L190)。例如 910C 容量设为 2，总共最多放 4 份表，合计最多 4 × 3,072 = 12,288 行。若本地图已占 1 份 1,564 行的表，普通执行最多再用 3 份、共 10,724 行。这里算的是位置表，执行图本身仍只有 2 个槽位。

清空图缓存时，图条目、预热记录和普通位置表一起清掉。加载新权重前也会清理。早期完整服务的在线权重热重载未成功走完，因此还不能把这条清理逻辑当成线上热重载已验证。

## 5　融合和录图可以分开测

前四节讲的是怎么重复执行。融合改变的是每次执行的工作本身。以两步为例，先把新结果加回原值，再用这行数字的大小调整尺度。分开做时，第一步把结果写出去，第二步又把它读进来。合在一起时，设备可以在手头还有这些数时就接着计算。

### 视觉编码器里有哪些步骤可以合在一起

视觉编码器中的一个重复单元叫视觉块。先让各位置交换信息，再逐个位置更新特征。下面把当前特征记为 x。RMSNorm 调整每一行的数值尺度，Q、K、V 分别表示查询、用于匹配的键和被取回的值。下面是为了说明数据依赖而展开的计算，省略头维度和设备通信。

```text
n1          = RMSNorm(x)
q, k, v     = 投影、切分、给 q 和 k 加二维位置信息
context     = Attention(q, k, v)
r           = x + 输出投影(context)
n2          = RMSNorm(r)
gate, up    = 分开读取同一次前馈投影的两部分
x_next      = r + 下投影(SiLU(gate) × up)
下一层输入   = RMSNorm(x_next)
```

若每个小步骤都单独调度，主机要不断准备参数和下发任务，设备还要反复写入、读回临时张量。1214 的视觉塔有 32 个块，单层很短的操作也会重复很多次。

| 相邻步骤 | 本层做法 | 仍要单独处理的部分 |
| --- | --- | --- |
| QKV 切分和旋转 | 直接从投影结果读出各头并写入目标 Q、K、V | 线性投影本身、注意力 |
| 残差加法与下一次归一化 | 一次同时准备后续所需的残差和归一化结果，或分阶段保留原生归约 | 950DT 对均值归约顺序有要求 |
| 前馈分支 | 对同一投影的 gate 做 SiLU，再与 up 相乘，写入下投影需要的位置 | 前后两次矩阵乘法 |
| 头分组重排 | 910C 可用专用转置将数据排成目标布局 | 跨卡数据交换仍由框架安排 |

第一层没有上一层可合并的残差更新，要先单独做输入归一化。最后一个块也要留下塔的最终输出。可复用的中间缓冲区必须等最后一个读者完成。例如 910C 的局部 QKV 读取完归一化结果后，注意力输出才可以覆盖对应区域。需要用当前数据作为 AllGather 源时，源和目标还要分开。

### 两个开关分别改变什么

| 融合 `SGLANG_NPU_VIT_FUSION` | 图槽位 `SGLANG_NPU_VIT_GRAPH_CAPACITY` | 满足设备条件时的行为 |
| --- | --- | --- |
| 0 | 0 | 默认。原生执行，仍可复用网格位置表 |
| 1 | 0 | 融合执行，每次由主机发起，适合先测低复用请求 |
| 0 | 正整数 | 符合条件的本地图可以回放，分片路径不录图 |
| 1 | 正整数 | 本地和支持的分片路径都可申请槽位，共用预算 |

容量表示**每个视觉图缓存实例能保存的执行图条目数**，单位不是 MB，也不是请求数。容量 4 不意味着有四张卡，更不能保证同时容纳四种任意尺寸。

<details>
<summary>启动前的环境变量 · 三组对照和算子依赖</summary>

若已有可用的原生启动命令，可以在启动服务前用以下环境做第一组对照。每组都重新启动进程，保持模型、图片次序和并行配置不变。

```bash
# 第一组，原生基线
export SGLANG_NPU_VIT_FUSION=0
export SGLANG_NPU_VIT_GRAPH_CAPACITY=0
```

```bash
# 第二组，隔离融合的收益
export SGLANG_NPU_VIT_FUSION=1
export SGLANG_NPU_VIT_GRAPH_CAPACITY=0
```

```bash
# 第三组，在已融合的基础上观察录图和复用
export SGLANG_NPU_VIT_FUSION=1
export SGLANG_NPU_VIT_GRAPH_CAPACITY=4
```

融合需要支持相应视觉算子的 sgl-kernel-npu。模型的头数、投影宽度、Q 与 KV 布局、旋转路径也要满足准入条件。旧 wheel 缺少对应实现时会有回退路径。仅检查环境变量还不够，先查启动警告，再看 profiler 中实际出现的算子。任务队列模式 2 不尝试录图，仍允许普通执行复用网格表。服务不应为了开启一个可选优化而更改整个进程的队列模式。

</details>

## 6　省下的时间要多久才能补回录图成本

这里换成单卡（TP1）计时，输入网格也换成 34 × 46。开头 80 张照片的记录用于解释复用次数，不参与下面的耗时计算。起点是卡上的固定种子 BF16 patch，终点是完整图像段并同步。每种网格 25 次，稳态取第 6 至 25 次的 P50，捕获当次单列。容量为 2。

| 设备 | 原生 | 只融合 | 融合加回放 | 捕获当次 |
| --- | ---: | ---: | ---: | ---: |
| Ascend 910C | 25.41 ms | 17.96 ms | 17.75 ms | 39.65 ms |
| Ascend 950DT | 16.19 ms | 10.99 ms | 8.28 ms | 47.75 ms |

先只读 950DT 这一行。打开融合，16.19 ms 降到 10.99 ms。再启用录图，捕获那次比只融合多花 47.75 − 10.99 = 36.76 ms。以后每次回放能省 10.99 − 8.28 = 2.71 ms。回放 13 次只省 35.23 ms，第 14 次才累计省到 37.94 ms。

把只融合的耗时记为 F，回放记为 R，捕获当次为 C。若预热与普通融合的代价相同，每次回放省 `F − R`，捕获相对普通融合多花 `C − F`。想让回放补回捕获成本，需要的**后续回放次数**粗估为 `ceil((C − F) / (F − R))`，前提是 F 大于 R。

- 950DT，约需 14 次后续回放。如果先预热两次，第 3 次捕获，那么到第 17 次兼容调用才补回这笔开销。这里数的是进入视觉塔、能用同一份图的调用。直接命中图像向量缓存的请求不计入。
- 910C，`21.69 / 0.21`，约需 104 次。分母很小，轻微波动就可能大幅改变估算。

这是用中位数近似的量级估计。它没有纳入首次通信初始化、显存压力、形状切换或缓存淘汰。若回放本身更慢，就没有这个简单模型下的回本点。历史 950DT TP4 的 80 × 100 网格便有这样的记录，稳态只融合为 25.07 ms，加回放为 25.61 ms。同组另外记录的 16 次累计分别为 442.32 ms 和 1,350.98 ms，后者首次调用就用了 790.29 ms，不能把差额全算到捕获上。

**配置建议。** 大多数图片形状只出现一两次，先测只融合。稳定的缩略图流量再测试有限容量，分别看第一张、捕获当次、稳定回放和一整段真实请求的总耗时。使用内容不同而布局相同的图，避免被图像向量缓存直接绕过。

## 7　清掉一张卡的记录后，重新检查输出

CPU 测试通过 369 项及 100 个子测试。使用配套算子 `ae9cf84388`，910C 通过 19 项设备测试和 21 个子测试，跳过 1 项。950DT 通过 16 项和 19 个子测试，跳过 4 项。跳过项针对另一种设备。

CANN 9.3.0.P250、真实视觉权重、固定种子 BF16 patch、TP4、融合打开、容量 6。910C 每个 rank 109 次调用，950DT 每个 rank 97 次，返回段与本地逐图参考逐元素相同。测试包含只清一张卡的分片图、全清后重新捕获、相同长度换方向和不同的本地缺图列表。910C 全清后的九次调用中，前六次没有分片图，第七次出现一份，随后两次复用。

<details>
<summary>想一想 · 同一张照片发九次，后八次都命中了图像向量缓存。视觉执行图能回放八次吗？</summary>

后八次直接拿到了向量，没有进入视觉编码器，因此不会多出这八次回放。想看回放，应该换成内容不同、布局相同的图片。

</details>

## 源码精读

[**SGLang #62103**](https://github.com/sgl-project/sglang/pull/62103)　·　[源码版本 `0d39e59a26`](https://github.com/sgl-project/sglang/commit/0d39e59a2682c1bf983b2a676d7ec3346566ac06)　·　[只看本层的改动](https://github.com/AkiYangDev/sglang/compare/70db1c868968490eb32ed9fe21645677c5475937...0d39e59a2682c1bf983b2a676d7ec3346566ac06)

本层接在 [SGLang #62102](https://github.com/sgl-project/sglang/pull/62102) 的打包与分片之后。可选融合使用 [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) 的算子。

### 第六次结束时为什么还没有图

看第 1 节时间线的第三行，也就是 Ascend 910C 分片路径。要数的是同一布局此前已经执行过多少次。

[dsv41_vit_graph.py 第 268–285 行](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L268-L285)

![GitHub 源码，红框圈出第 279 至 284 行。第六次结束时为什么还没有图。](plates/code-3-dsv41_vit_graph-268.png)

- 第 268 至 269 行先看已有图，命中就提出回放。第 270 至 277 行单独处理容量已满的情况。红框只处理仍有空槽的新布局。
- 第 279 行选择预热门槛。第 282 行看的是本次开始前已完成的预热次数。以 910C 为例，第六次进来时只有 5 次记录，所以仍然走普通执行。
- 第七次进入时 `seen[key]` 已经等于 6，本卡才提出捕获。第 285 行返回计划，还要与其他进程达成一致。提议捕获本身不会立即录图。

<details>
<summary>展开红框内的代码（第 279–284 行）</summary>

```python
warmups = _SHARD_WARMUP_RUNS_910C if is_npu_arch22() else _WARMUP_RUNS
action = (
    GraphAction.CAPTURE
    if self.seen.get(key, 0) >= warmups
    else GraphAction.EAGER
)
```

</details>

### 区分每次都更新和只在方向变化时更新的输入

第 2 节里，横图变竖图，输入和坐标都要更新。同方向换内容，只更新输入。

[dsv41_vit_graph.py 第 318–338 行](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L318-L338)

![GitHub 源码，红框圈出第 333 至 338 行。区分每次都更新和只在方向变化时更新的输入。](plates/code-3-dsv41_vit_graph-318.png)

- 第 319 至 321 行把逐图长度放进键，防止总长度相同的不同图片组合错误复用。
- 第 333 行只要命中本地图就写入本次 patch。第 334 至 335 行另外检查二维网格。图片内容变化、方向不变时，只执行前者。横竖图切换时两者都执行。
- 第 336 行不论刚捕获还是已有图都要执行回放。第 338 行返回复制出的张量，随后可以安全地复用静态输出区。

<details>
<summary>展开红框内的代码（第 333–338 行）</summary>

```python
    entry.patches.copy_(patches)
    if entry.grids != grids:
        self._switch_grid(tower, entry, grids, stream.npu_stream)
entry.graph.replay()
# Never expose the replay buffer to another image or the embedding cache.
return entry.output.clone()
```

</details>

### 把最后一个字节留给执行动作

第 3 节的四卡动作 2、1、2、2，只在前面的布局摘要相同时才有比较的意义。

[vision.py 第 335–348 行](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L335-L348)

![GitHub 源码，红框圈出第 342 至 347 行。把最后一个字节留给执行动作。](plates/code-3-vision-335.png)

- 第 336 至 339 行收尾先前的主机通信，再等待这次交换完成。第 340 行若全部字节相同，可以直接使用原计划。
- 第 342 行，`peers[:, :-1]` 取每个进程消息除最后一字节外的部分。这里不同意味着执行布局有冲突，返回 `False`。此时不能靠取最小值解决。
- 第 347 行只在布局兼容时读取末列。若值为 `[2, 1, 2, 2]`，最小值是 1。已经有图的进程也会改为捕获，与缺图的进程执行相同动作。

<details>
<summary>展开红框内的代码（第 342–347 行）</summary>

```python
if not torch.equal(peers[:, :-1], outgoing[:, :-1]):
    return False
# Stay eager while any rank warms up. Once ready, recapture together
# if a peer lost its graph, even on ranks that could already replay.
if graph_plan is not None:
    graph_plan.action = GraphAction(peers[:, -1].min().item())
```

</details>

**源码路线。** 先读 [`vision_execution`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L686-L719) 和 [`_plan_shards`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L382-L401)，再看 [`plan_shard`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L254-L285)、[`_exchange_image_plan`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L301-L351)、[`_switch_grid`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L298-L309)。理解边界时，可对照 [`test_packed_graph_requires_matching_image_boundaries`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/test/registered/unit/npu/graph_runner/test_dsv41_vit_graph.py#L330-L347) 与 [`test_replace_only_cold_shard_after_rank_consensus`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/test/registered/unit/npu/graph_runner/test_dsv41_vit_graph.py#L218-L253)。想了解固定地址与回放的一般原理，可看 [PyTorch 的图执行入门](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。上面的 NPU 阈值和协商规则以本版源码为准。

## 在对应提交上做一次小范围验证

在已经安装该版本 SGLang 和测试依赖的环境里，从 SGLang 仓库根目录运行。第一条检查同长度不同边界、各卡预热、旧图替换与位置表刷新。第二条需要可用的 Ascend 设备和匹配的 torch_npu、sgl-kernel-npu。验证融合还要安装包含 [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) 的实现。

```bash
python3 -m pytest -q -rs test/registered/unit/npu/graph_runner/test_dsv41_vit_graph.py test/registered/unit/npu/dsv4/test_dsv41_vision.py
python3 -m pytest -q -rs test/registered/npu/accuracy/test_npu_vision_blocks.py test/registered/unit/npu/moe/test_npu_topk.py::TestVisionTopk
```

先确认没有失败，再看 `-rs` 给出的跳过原因。上面的命令只运行相关测试子集，完整套件统计见前文。单进程的模拟通信测试也无法替代真实多卡联合执行。

## 下一步 · 融合后保留哪些中间结果

少一次设备读写，能不能顺便去掉一次精度转换？[视觉算子与精度](04-kernels.md) 用 −2 和 5 算出两个不同的答案。

---

[概念入门](00-introduction.md)　·　[图像输入与拼接](01-inputs.md)　·　[多图与多卡并行](02-parallel.md)　·　融合与图回放　·　[视觉算子与精度](04-kernels.md)
