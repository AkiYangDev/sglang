# 从 MindStudio Profiling 到多模态性能优化

给 DeepSeek V4.1 发一张 574 × 424 的猫图。四张 Ascend 910C 一起处理这张 JPEG。从读取内存中的图片字节，到生成语言模型能用的图像向量，耗时中位数从 **19.01 ms 降到 17.41 ms**。

这次优化集中在视觉编码器里一个反复执行的步骤。注意力和前馈网络每算出一份新结果，都要把它加回原来的特征，再把每行数字调整到合适的尺度。在这次采集的进程里，这一步重复了 64 遍。原来每遍要先后执行三个设备任务，改完后只发起一个。

在下面的时间线上，可以看见这三个任务依次执行，再对照源码找出中间那份数据的去向。第 7 节给出了关闭 profiler 后的 28 个计时点。要跟着操作，可以先下载文件，复算现有记录不需要连接服务器。

[下载时间线与复算脚本](vision-profile-sample.zip)　·　[在线查看实验文件](vision-profile)　·　[原始实验记录](https://github.com/AkiYangDev/sglang/tree/6e1296b39614beac8128bdd16b1309d1307ff261/residual-norm)

第一次用 MindStudio Insight，可以先把第 2 节的六段时间线找出来，跟到第 3 节的任务 24。它在设备上只占 14.98 微秒。第 4 节沿着这一个任务找到发起它的 `torch.mean`，第 6 节再查融合后相同位置还剩哪些任务。

## 1　一次图像请求的计时范围

图片进入服务后，先解码、调整大小、切成小块。视觉编码器读取这些小块，算出它们之间的联系。最后，对齐层把视觉特征整理成和文字向量一样宽的数字行。语言模型拿到图文输入，才开始根据问题生成回答。

这张猫图经过处理，纵向 34 块、横向 46 块，视觉编码器要读 **1,564 块**。到语言模型这边，相邻小块会被合并，加上换行和首尾标记，共占 **206 个位置**。[图像编码与图文输入](https://github.com/AkiYangDev/sglang/issues/52) 里有这两个数的计算过程。

实验留了两份记录，起点不同。

| 记录 | 计时起点 | 结束位置 | 用途 |
| --- | --- | --- | --- |
| MindStudio 时间线 | 主机已准备好图像输入，开始执行并行编码 | 图像段组装完毕，设备同步返回 | 定位重复执行的操作 |
| 关闭 profiler 的独立计时 | 从内存中的 JPEG 字节开始，包含主机预处理 | 同上 | 比较完整视觉路径的耗时 |

设备同步是指主机在这里等设备完成已提交的工作。否则，Python 函数返回时，NPU 可能还在执行。开头的 19.01 和 17.41 ms 来自第二行。两份记录都没有计入服务排队、语言模型预填充和文字生成。

## 2　六次执行的时间线

Profiling 会记录一段程序里各项工作的开始时间和持续时间。用 MindStudio Insight 打开采集结果，在 **Timeline** 里从左往右读，横向表示时间。每一行是一个执行线程或设备流。在同一缩放比例下，色块越宽，表示这项工作持续得越久。手机上点开截图可以放大查看任务名和时间。

![MindStudio Insight 时间线。Thread 109 的六个窗口下面，前三次主要在 Stream 121，后三次主要在 Stream 134。](plates/09-mini-overview.png)

**先看最上面的 Thread 109。** 这是主机上运行 Python 的线程。六个长条是测试程序主动标出的六次调用。名字里的 `native` 是这份测试脚本沿用的标签。两组都已经启用了视觉块融合，只改变残差更新和归一化的实现。

| 标记 | 实际执行的代码 |
| --- | --- |
| `native_0_0`、`native_0_1`、`native_0_2` | 旧版，每次残差更新分三步执行 |
| `native_1_0`、`native_1_1`、`native_1_2` | 新版，每次残差更新调用融合算子 |

**再往下看 Ascend Hardware。** 四个协作进程在组内编号为 0 到 3，这里只采了 rank 0。Stream 是 NPU 上按顺序执行任务的队列。前三次调用的大部分计算出现在 Stream 121，后三次在 Stream 134。两条流都来自这一个进程。Stream 47 上还有其他计算，后面的整段计数也包括它。

**点一个色块，读下方的 Slice Detail。** 图中白框选中了旧版第三次调用 `native_0_2`。`Wall Duration` 显示 `17ms455us170ns`，即 17.45517 ms。这个时长包括主机在该标记内等待设备的时间。不同轨道可以同时工作，把上下几行的时长相加就可能重复计算。

<details>
<summary>本地打开时间线与定位色块</summary>

1. 解压文章开头的文件，进入 `vision-profile`。在 MindStudio Insight 的 **Import Data** 中导入 `vision_ascend_pt`，也可以直接打开其 `ASCEND_PROFILER_OUTPUT` 下的 `trace_view.json`。本文用 Insight 26.3.0。
2. 在 **Timeline** 展开 Python 和 Ascend Hardware。搜索 `native_0_0`，点到第一段，再定位 `_add_square_kernel` 的第一次出现。核对 **Stream 121** 和下文的原始时间戳。
3. 将可见范围缩到约 64 μs。下方选择 **Slice Detail**，单击相邻任务即可换看详情。切到 `native_1_0` 时，换到 **Stream 134**，查 `_add_rmsnorm_kernel`。
4. 如果左侧出现 `Stream Merged`，只看见选中框，先核对下方的任务名和时间戳，再用随文按流整理的 JSON 定位。空白轨道本身不足以判断 NPU 是否空闲。

文中的 GitHub 代码截图保留了原始行号，红框是阅读标注。时间线截图由 MindStudio 从随文 JSON 直接渲染。我们从原始导出中保留了 6 个主机标记、3,696 条计算任务和相应的轨道信息。逐条核对了设备任务的名称、流、任务编号、开始时间和时长。其余主机调用、通信和同步事件没有放入这份教学摘录。截取范围改变后，界面上的相对零点可能移动，跨文件查找请用 `Start (Raw Timestamp)`。

</details>

## 3　从算子统计定位到一组连续任务

在完整采集里切到 **Operator**，按计算算子类型分组，按 `Total Time(μs)` 降序显示前 15 项。下图来自完整采集。手边只有教学包时，用 `ASCEND_PROFILER_OUTPUT/op_statistic.csv` 查统计，回到 `trace_view.json` 看任务的先后顺序。教学时间线省略了通信等事件，单独打开 JSON 看不到完整的 Operator 表。

![MindStudio Operator Details，按累计任务耗时排序。ReduceMean 共 198 次，平方、缩放和融合任务各 192 次。](plates/09-operator.png)

拿 `ReduceMean` 这一行练习。它对一组数取平均值。`Count` 是 198，`Total Time` 是 2,435.60 μs，除下来每次约 12.30 μs。**这张表合并了新旧两组共六次调用。** 单看 198，还分不出是哪一组在反复求平均。

另一个线索是 `_add_square_kernel` 和 `_scale_kernel`。它们在表里各出现 192 次。回到旧版第一段，按单次调用重新统计。

| 旧版第一段 `native_0_0` | 次数 | 任务耗时之和 |
| --- | ---: | ---: |
| 矩阵乘法 MatMulV2 | 99 | 4.786 ms |
| 融合注意力 FusedInferAttentionScore | 32 | 2.513 ms |
| 残差相加与平方 | 64 | 0.599 ms |
| 按行取均值 | 65 | 0.791 ms |
| 归一化缩放 | 64 | 0.558 ms |

矩阵乘法的累计时间最大，但 99 次调用可能来自不同层，输入大小、用途和可替换的实现都得分开看。表格还没告诉我们，改哪一次乘法能省下多少时间。

后三行却有一个可以马上核对的规律。两项各 64 次，另一项多一次。先在 Timeline 上查这三项是否总挨着，再从源码确认前一步写出的矩阵是不是只给下一步用。两点都成立，就值得尝试把它们放到一个设备任务里。多出的那次均值先记下来，等改完再查它还在不在。

再看 Operator 截图表首的 `alltoallvcAicpuKernel`。它属于另一类跨卡通信相关任务。Operator 汇总的范围比教学时间线更广，任务之间还可能重叠。仅凭这一行的累计时间，无法算出把通信提速后一次请求会提前多久结束。

### Stream 121 上的三个任务

![旧版 64 微秒视野，左边绿色矩阵乘法后依次为加法与平方、取均值、缩放，白框选中取均值。](plates/09-ms-split.png)

沿着 **Stream 121** 读。左侧绿色的矩阵乘法刚结束，紧接着有两段蓝色和一段橙红色。右边更长的 `GroupedMatmul` 已经属于后面的计算。白框选中的是中间那段蓝色。

下方 `Title` 给出了完整名字 `aclnnMean_ReduceMeanAiCore_ReduceMean`。选中框内的文字被截短时，以详情为准。`Wall Duration` 的 `14us980ns` 等于 14.98 μs。1 毫秒是 1,000 微秒，1 微秒是 1,000 纳秒。

任务 23 是 `_add_square_kernel`，负责残差相加与平方。任务 24 求每行的均值。任务 25 是 `_scale_kernel`，用均值和权重调整这一行。

| 任务 | 起止时间（μs） | 耗时（μs） |
| --- | ---: | ---: |
| 23 加法与平方 | 0 – 9.66 | 9.66 |
| 24 取均值 | 10.86 – 25.84 | 14.98 |
| 25 缩放 | 26.62 – 34.92 | 8.30 |

上表把任务 23 的起点设为 0，时间单位都是 μs。三个任务本身合计 **32.94 μs**。从第一个开始到最后一个结束，经过了 **34.92 μs**。多出的 1.98 μs 分成两段，分别是 1.20 和 0.78 μs。这里能确认相邻计算任务之间有间隔。要判断期间是否有同步、依赖等待或其他活动，还需要完整轨道。

### 从任务 24 查回 Python 调用

在 `kernel_details.csv` 里按流号 121 和任务号 24 缩小范围，用 `Start Time(us)` 核对 `1798256656801318.720`。这一行的输入有 388 行、1,024 列，输出有 388 行、1 列。行数没动，列数从 1,024 变成 1，这就把源码搜索范围缩小到“对每行求一个值”的操作。

顺着同一条流再看左右两边。任务 23 产生平方值，任务 25 要用每行的均值做缩放。带着这两个相邻操作去读下一节，才能把设备任务和具体的 `torch.mean` 对上。只搜 `mean`，还会找到视觉编码器开头那一次。

<details>
<summary>另外两个任务的原始详情与时间戳换算</summary>

![选中任务 23，平方内核的持续时间为 9 微秒 660 纳秒。](plates/09-ms-square.png)

![选中任务 25，缩放内核的持续时间为 8 微秒 300 纳秒。](plates/09-ms-scale.png)

第一张的原始开始时间是 `1798256656801307860` ns，中间任务从 `1798256656801318720` ns 开始。先用整数相减得到 10,860 ns，再除以 1,000 得 10.86 μs。保留这 19 位整数，可以避免先转浮点数时丢掉时间戳末尾几位。

</details>

## 4　沿着 SGLang 源码找到 64 次更新

把视觉编码器里的数据想成一张表。每个图像小块对应一行，本例每行有 1,024 个数。一层注意力算完，会给每行产生一份更新量。原来的特征记为 `x`，更新量记为 `branch`。把两者相加得到下一步要保留的特征，代码叫它 `residual`，即残差连接的输出。

后面的计算还要一份调整过数值尺度的特征，代码叫它 `normed`。这里用的 RMSNorm 可以先用两个数来理解。假设相加后这一行是 `[3, 4]`，平方得到 `[9, 16]`，均值是 12.5。每个数都除以同一个 √12.5，约得到 `[0.8485, 1.1314]`。为了便于手算，暂时把权重设为 1，忽略防止分母为零的小量和存储时的舍入。

### 每个视觉块的两处调用

[vision_blocks.py 第 304–327 行](https://github.com/AkiYangDev/sglang/blob/497c17a173058cfca62766c84a35587d12700166/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L304-L327)

![视觉块的主循环，红框标出注意力之后和前馈网络之后的两次残差更新。](plates/code-9-new_blocks-304.png)

<details>
<summary>截图中的源码文本</summary>

```python
for i, block in enumerate(blocks):
    branch = _attention(
        block.attn,
        normed,
        project,
        query_ends,
        ends,
        context_grid,
        projection_sizes,
    )
    residual, normed = add_rms_norm(residual, branch, block.norm2)
    if local_kv:
        gate_up = _grouped_linear(block.mlp.w1, normed)
        hidden = packed_silu_mul(gate_up)
        branch = (
            _grouped_linear(block.mlp.w2, hidden)
            if down_grid is None
            else _project_grid_rows(block.mlp.w2, hidden, down_grid, rows)
        )
    else:
        branch = _project_images(_mlp, normed, projection_sizes, block.mlp)
    next_norm = blocks[i + 1].norm1 if i + 1 < len(blocks) else tower.norm
    residual, normed = add_rms_norm(residual, branch, next_norm)
return shard.gather(normed) if shard is not None else normed
```

</details>

从第 304 行进入循环。每过一个视觉块，会经过两个红框。

- **第 314 行**接收注意力分支的结果。赋值号左边有两个返回值。`residual` 留给下一次相加，`normed` 接着送入前馈网络，后者对每个位置的特征做一次变换。
- **第 325、326 行**接收前馈分支的结果。这次要用下一块的输入归一化权重。到了最后一块，用的是视觉塔末尾的 `tower.norm`。

模型有 32 个这样的视觉块。每块更新两次，单图就有 **32 × 2 = 64 次**。回到时间线，旧版的三段计算在一轮里连续出现了 64 组，正好和这里的循环对上。

### 旧版的三次设备调用

[vision_blocks.py 第 49–60 行](https://github.com/AkiYangDev/sglang/blob/f18b40b9d341235f848c8e79b4846729b37c20ae/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L49-L60)

![旧版 ResidualNorm 的加法与平方、原生均值和缩放调用。](plates/code-9-old_blocks-49.png)

<details>
<summary>截图中的源码文本</summary>

```python
def __call__(self, x, branch, norm):
    # After the first addition, x is the residual output buffer itself.
    add_residual_square(x, branch, out=self.add_outputs)
    for squares, means in self.reductions:
        torch.mean(squares, dim=-1, keepdim=True, out=means)
    rmsnorm_from_mean_square(
        self.residual,
        self.stats,
        norm.weight,
        norm.variance_epsilon,
        out=self.normalized,
    )
```

</details>

第 51 行 `add_residual_square` 会写两份结果。保留的残差供后面相加，平方矩阵交给第 53 行 `torch.mean`。参数 `dim=-1` 表示沿最后一维计算，所以 1,024 列最后只剩一个均值。`keepdim=True` 保留这一列的维度，便于后续按行缩放。第 54 行开始的调用读取残差、均值和权重，写出归一化结果。

把这里的输入输出和上一节的任务 23、24、25 对起来，融合的理由就具体了。**同一行的平方只为求出这一行的均值服务。** 如果一个设备程序已经拿到了整行，就可以在内部求完均值并完成缩放，省下整张平方矩阵的写出和读回。

<details>
<summary>rank 0 的 388 行输入与临时矩阵大小</summary>

本次四卡分工记录为 `[388, 388, 388, 400]`，合起来仍是 1,564。这个版本的[分片长度计算](https://github.com/AkiYangDev/sglang/blob/497c17a173058cfca62766c84a35587d12700166/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L166-L187)会维持注意力算子的对齐条件。这里每组 4 行，平均分是 391，向下取到 4 的倍数得到 388，前三卡各取 388，末卡取剩下的 400。

在这个进程上，一张平方矩阵有 `388 × 1,024` 个 FP32 数，每个占 4 字节，共 1,589,248 字节，约 1.52 MiB。把一整张矩阵交给下一个任务，要先写一遍，再读一遍。这里算的是张量大小，不能直接据此推断外部显存的实际读写量，硬件缓存也会影响结果。

</details>

## 5　融合算子的计算顺序

### SGLang 的调用入口

[vision_blocks.py 第 62–73 行](https://github.com/AkiYangDev/sglang/blob/497c17a173058cfca62766c84a35587d12700166/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L62-L73)

![新版先检查融合实现，命中时直接返回两份结果，下面保留原路径。](plates/code-9-new_blocks-62.png)

<details>
<summary>截图中的源码文本</summary>

```python

def __call__(self, x, branch, norm):
    # After the first addition, x is the residual output buffer itself.
    if add_rmsnorm is not None:
        return add_rmsnorm(
            x, branch, norm.weight, norm.variance_epsilon, out=self.outputs
        )
    add_residual_square(x, branch, out=self.add_outputs)
    for squares, means in self.reductions:
        torch.mean(squares, dim=-1, keepdim=True, out=means)
    rmsnorm_from_mean_square(
        self.residual,
```

</details>

第 65 行先看 `add_rmsnorm` 是否可用。可用时，第 66 至 68 行把残差、分支输出、权重和小量 `eps` 交给它。`out=self.outputs` 指向预先准备好的两个输出缓冲区。这里直接返回，下面的 `torch.mean` 就不会再单独发起一次任务。

这次改动把执行方式封装在 `ResidualNorm` 里。外层第 314 和 326 行仍然拿到原来的两份结果，调用方不用区分设备。

<details>
<summary>算子注册与 Ascend 950DT 的执行路径</summary>

[vision_blocks.py 第 31–37 行](https://github.com/AkiYangDev/sglang/blob/497c17a173058cfca62766c84a35587d12700166/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L31-L37)

![按设备查找实现，缺少对应实现或设备不支持时保留原路径。](plates/code-9-new_blocks-31.png)

<details>
<summary>截图中的源码文本</summary>

```python

# Older wheels and Ascend 950 use the split path with a native FP32 mean.
try:
    add_rmsnorm = get_impl_by_name("multimodal.add_rmsnorm", "auto")
except (ImplementationNotFoundError, UnsupportedGenerationError):
    add_rmsnorm = None
```

</details>

第 34 行按名称查找当前设备的实现。注册表找不到实现或不支持当前设备代际时，`add_rmsnorm` 设为 `None`，随后继续执行拆分路径。这一版在 Ascend 910C 上启用了融合归约，950DT 保留原生 FP32 均值归约。不同设备的求和次序可能影响结果，本文的四卡收益只对应这次 910C 实验。

</details>

### 算子内部保留的一次舍入

[vision.py 第 195–203 行](https://github.com/AkiYangDev/sgl-kernel-npu/blob/7345c852b5e13de6a8deeeaff1d0c97f7439fdf3/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L195-L203)

![加法结果先舍入为 BF16，写出后再把同一份数值转成 FP32。](plates/code-9-triton-195.png)

<details>
<summary>截图中的源码文本</summary>

```python
@triton.jit
def _add_residual(x, branch, residual, idx, valid):
    a = tl.load(x + idx, valid[:, None], other=0.0).to(tl.float32)
    b = tl.load(branch + idx, valid[:, None], other=0.0).to(tl.float32)
    # The residual is rounded before it enters the next RMSNorm.
    summed = (a + b).to(tl.bfloat16)
    tl.store(residual + idx, summed, valid[:, None])
    return summed.to(tl.float32)
```

</details>

第 197、198 行把两份输入读成 FP32。第 200 行相加，随即转成 BF16。BF16 能表示的数比 FP32 稀疏，这次转换可能会舍掉一部分小数。第 201 行把结果写回残差缓冲区，第 202 行又把这份已经舍入的值转回 FP32。

这一来一回保证后续两条计算路径看到相同的残差。若把舍入推迟，下一次相加读到的是已经舍入的值，求平方却用上了更高精度的和，最后的输出就可能变动。可以对照[视觉算子的 BF16 舍入与精度验证](https://github.com/AkiYangDev/sglang/issues/56)里的数值例子。

[vision.py 第 238–247 行](https://github.com/AkiYangDev/sgl-kernel-npu/blob/7345c852b5e13de6a8deeeaff1d0c97f7439fdf3/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L238-L247)

![融合内核在同一程序中求均方、计算缩放系数、应用权重并写出。](plates/code-9-triton-238.png)

<details>
<summary>截图中的源码文本</summary>

```python
col = tl.arange(0, WIDTH)
idx = row[:, None] * WIDTH + col[None, :]
valid = row < tokens
fp = _add_residual(x, branch, residual, idx, valid)
# On arch22 the row reduction matches the native FP32 mean. Keep
# squares and scales on chip instead of spilling both between launches.
mean = tl.sum(fp * fp, axis=1) * (1.0 / WIDTH)
scale = _rms_scale(mean, eps)
y = (fp * scale[:, None]) * tl.load(weight + col)[None, :]
tl.store(out + idx, y.to(tl.bfloat16), valid[:, None])
```

</details>

第 241 行拿到刚才返回的 `fp`。第 244 行沿每行求平方和，再乘列数的倒数，得到均方。第 245 行算出每行的缩放系数。第 246 行把同一行的数乘以这个系数，再乘各列的权重。第 247 行才写出 BF16 的归一化结果。

![旧版三次设备调用通过平方矩阵和每行均值交换数据。融合后这两份中间值留在任务内部，残差和归一化结果仍需写出。](plates/09-buffer.png)

沿着图里的“平方矩阵”读一遍。原来任务 23 把它整张写出，任务 24 读完后，每行只留下一个数。现在同一行的数据在一个任务里就能完成这两步，算出的均值直接拿来缩放。平方、求均值和乘权重的数学步骤都还在。

残差要交给后面的加法，归一化结果要交给后面的计算，所以仍然有两个输出。复核融合实现时，两个输出都要比较。只看归一化结果，可能漏掉下一层才会读到的残差偏差。

## 6　回到时间线验证改动

### Stream 134 上的融合任务

![新版第一轮的 Stream 134，矩阵乘法和后续分组矩阵乘法之间的白框内只有一个融合任务。](plates/09-ms-fused.png)

在 `native_1_0` 里选中 `_add_rmsnorm_kernel`。和前面的 Stream 121 截图一样，左上角显示 **64 μs**。这次左边仍是矩阵乘法，右边仍是分组矩阵乘法，中间只有一个紫色任务。下方 `Wall Duration` 为 `8us980ns`。

两次截图都把选中项居中，白框的左边没有对齐。下图把这两次更新各自的开始时间设成 0，按同一刻度重画。上排两个小空隙就是之前算出的 1.20 和 0.78 μs。

![根据真实时间戳绘制的等比例比较。上排三个任务合计 32.94 微秒，跨越 34.92 微秒。下排为 8.98 微秒。](plates/09-duration.png)

这里只比较同一个位置上的一遍更新。后面各次更新的耗时会波动，整张图的收益需要逐次累加。

### 剩下的一次 ReduceMean

![新版第一轮开头的独立均值计算，白框左侧先做平方，详情给出 17 微秒 780 纳秒。](plates/09-next-initial.png)

这张图把视野放宽到 120 μs，定位在融合任务之前。白框左边的 `PowTensorScalar` 在做平方，白框中的 `ReduceMean` 用了 17.78 μs。它在新版第一轮里仍然存在。

[vision_blocks.py 第 270–277 行](https://github.com/AkiYangDev/sglang/blob/497c17a173058cfca62766c84a35587d12700166/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L270-L277)

![进入视觉块循环前先对输入做一次独立归一化。](plates/code-9-new_blocks-270.png)

<details>
<summary>截图中的源码文本</summary>

```python
    if projection_sizes is not None
    else [slice(start, end) for start, end in pairwise([0, *ends])]
)
norm = blocks[0].norm1
normed = norm(x) if len(images) == 1 else torch.cat([norm(x[i]) for i in images])
rows = slice(None) if shard is None else shard.rows
residual = x if shard is None else x[rows]
attn = blocks[0].attn
```

</details>

第 273 行取第一个视觉块的输入归一化层，第 274 行直接对输入做归一化。这时还没有来自上一个视觉块的分支结果可以相加。处理这张单图时，这一步独立执行一次。

因此旧版每轮有 64 次更新里的均值，再加最开始这一次，共 65 次。新版每轮只有开头的一次独立均值。回到 Operator 表，**3 × 65 + 3 × 1 = 198**。融合内核内部仍会求均值，只是这些计算不再单独出现在 `ReduceMean` 那一行。

### 六个窗口的逐次统计

下面按任务的开始时间归入对应区间，含起点、不含终点。表里两列时间的单位都是毫秒。最后一列只累加残差平方、独立均值、缩放或融合任务的时长，包含那一次开头的均值。

| 标记 | 标记跨度 | 归一化耗时之和 |
| --- | ---: | ---: |
| native_0_0 | 18.00175 | 1.94762 |
| native_0_1 | 17.55588 | 1.95246 |
| native_0_2 | 17.45517 | 1.95188 |
| native_1_0 | 16.03761 | 0.55832 |
| native_1_1 | 15.76863 | 0.55652 |
| native_1_2 | 15.75082 | 0.55896 |

旧版三轮各有 680 个计算任务，新版三轮各有 552 个。每轮少了 680 − 552 = **128 个计算任务**，正好对应 64 次更新各少两个任务。每轮的融合注意力仍为 32 次。这个核对能帮助发现少执行一层、只统计到半张图之类的错误，输出数值还要另外检查。

两组最后一列分别取中位数，得到 1.95188 ms 和 0.55832 ms。**这些任务累计耗时下降了 71.4%**。它们只占整个视觉流程的一部分。

作为复核，可以先手算一次任务数。旧版每轮有 `64 × 3 + 1 = 193` 个相关任务，新版有 `64 × 1 + 1 = 65` 个。两边的 `+1` 都是视觉编码器开头的独立均值。因此，71.4% 对应表里的这组任务。要知道用户发来的图片能早多久准备好，还需要把预处理和其他视觉计算一起计时。

## 7　关闭 profiler 后的视觉路径复测

这次采集里，旧版和新版各有三次调用，能看清设备任务的变化。接下来用同一张 JPEG 的字节作为计时起点，包含前端处理、设备预处理、视觉编码、对齐、图像段拼装和最后的同步。两种实现都关闭预处理缓存，不复用图像向量，每次只处理一条请求。

测试先让两组各预热 8 次。正式计时以旧、新、新、旧的次序交替执行，每组各取 14 次。这样同一批数据里，两个版本都有先跑和后跑的机会。图上每个点是一条记录，左右位置表示毫秒数。太靠近的点上下错开放置，竖线标出中位数。

![同一张 JPEG 的 28 次独立计时。上排拆分路径中位数 19.01 ms，下排融合路径中位数 17.41 ms。](plates/09-latency.png)

以旧版为例，把 14 个值从小到大排好，取第 7 和第 8 个值的平均数。`(18.976047 + 19.049358) ÷ 2 = 19.0127025 ms`。新版用同样的方法得到 17.407958 ms。两者相差 **1.6047445 ms**，除以旧版耗时得到 **8.44%**。

同一组四卡实验还测了另两张 JPEG。下表列出每张图的网格尺寸和两组 P50，时间单位为毫秒。

| 图片 | 旧版 | 新版 | 降幅 |
| --- | ---: | ---: | ---: |
| 猫图 34 × 46 | 19.01 | 17.41 | 8.44% |
| 狗图 46 × 34 | 19.10 | 17.65 | 7.61% |
| 大图 78 × 110 | 80.33 | 78.21 | 2.63% |

大图省下 2.12 ms，比猫图的 1.60 ms 还多，降幅却最小。它原本就要花约 80 ms，减少 2 ms 对总耗时的影响有限。判断这次改动对实际业务的帮助，还要看请求中不同尺寸的占比和需要重新编码的图片数。

对同一张猫图，归一化任务之和少了约 1.39 ms，整条视觉路径的中位数少了约 1.60 ms。这两个数来自不同轮次，计时起点也不同。用它们相减，无法给前端或调度分配剩余的 0.21 ms。要看客户端的等待时间，可以接着读[多模态请求的调度与首 Token 延迟优化](https://github.com/AkiYangDev/sglang/issues/59)。

<details>
<summary>测试版本、精度校验和适用范围</summary>

- 模型为 DeepSeek-V4.1-Flash-1214，加载 266 个视觉相关权重张量。使用 Ascend 910C、CANN 9.3.0.P250 B221、PyTorch 2.15.0、torch_npu 2.15.0.dev20261120。四卡注意力并行组内每个进程有两个图缓存槽位。本文给出 rank 0 的时间。
- 旧版为 [SGLang f18b40b9d3](https://github.com/AkiYangDev/sglang/commit/f18b40b9d341235f848c8e79b4846729b37c20ae)，新版为 [497c17a173](https://github.com/AkiYangDev/sglang/commit/497c17a173058cfca62766c84a35587d12700166)。[两个版本的差异](https://github.com/AkiYangDev/sglang/compare/f18b40b9d341235f848c8e79b4846729b37c20ae...497c17a173058cfca62766c84a35587d12700166)只涉及 `vision_blocks.py`。两组都加载 [sgl-kernel-npu 7345c852](https://github.com/AkiYangDev/sgl-kernel-npu/commit/7345c852b5e13de6a8deeeaff1d0c97f7439fdf3)。截图对应实验当时的版本。后续设计见 [SGLang #62103](https://github.com/sgl-project/sglang/pull/62103) 与 [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291)。
- 单卡的 10 组输入与原生视觉向量对照。两卡、四卡、八卡各 13 组输入，在每个进程上对照拆分和融合结果，绝对与相对容差均设为 0。还检查了各卡缓存命中不同、一张卡清掉执行图后的恢复。这里验证到图像向量，未比较生成答案。
- 本文复查已有采集和计时记录。随文脚本重算这些数据，不会加载模型或启动服务。

</details>

## 8　本地复算与新场景采集

### 用现有记录复算

[下载压缩包](vision-profile-sample.zip)，解压后进入 `vision-profile` 目录。脚本只用 Python 标准库，电脑上没有 NPU 也能运行。

```bash
python check.py
```

先看每个窗口的 `groups=64`，再看下面几行。

```text
arm 0: median norm sum = 1.95188 ms
arm 1: median norm sum = 0.55832 ms
cat: 19.01270 -> 17.40796 ms  saved=1.60474 ms  reduction=8.44%
```

[check.py](vision-profile/check.py) 先把 JSON 里的事件同设备任务表核对，再按标记分组。旧版只在同一条流上连续遇到平方、均值、缩放时才算一组。新版直接数融合调用。脚本最后从 [vision.csv](vision-profile/vision.csv) 独立计算完整视觉路径的中位数。新采集的流编号和任务名可能变化，脚本里的 121 和 134 只适用于本文样本。

### 在已有测试里标记一段视觉计算

已经有可用的 NPU 单图测试时，可以沿用原来的模型、请求和图片顺序，加上一个有明确起止位置的标记。下面是示意代码。`encode` 代表测试里已有的同步调用入口，`prepared` 是主机准备好的输入。外层需已开启采集，并把这个调用放进有效采集周期。

```python
import torch
from torch.profiler import record_function

def profile_vision(encode, prepared):
    torch.npu.synchronize()
    with record_function("vision_encode"):
        result = encode(prepared)
        torch.npu.synchronize()
    return result
```

第一次同步放在标记外，等前面的工作结束。第二次放在里面，让标记包含这次设备工作的完成时间。多卡运行时，所有参与者都要执行相同次序的集合通信。本例只在 rank 0 打开采集，其他进程照常参与计算。

<details>
<summary>单卡测试的 torch_npu 采集示例</summary>

这里假设模型已加载、图片已准备好，`encode(prepared)` 可以重复执行并且每次都进入视觉编码器。先跑常规预热，再执行这段代码。采用与本文实验相同的采集周期设置，把一次预热和一次正式采集分开。每次用新的输出目录。

```python
from torch_npu import profiler as pf

config = pf._ExperimentalConfig(
    profiler_level=pf.ProfilerLevel.Level1,
    export_type=[pf.ExportType.Db, pf.ExportType.Text],
)
with pf.profile(
    activities=[pf.ProfilerActivity.CPU, pf.ProfilerActivity.NPU],
    schedule=pf.schedule(wait=0, warmup=1, active=1, repeat=1),
    record_shapes=False,
    profile_memory=False,
    with_stack=False,
    experimental_config=config,
    on_trace_ready=pf.tensorboard_trace_handler("./vision_run"),
) as prof:
    for _ in range(2):
        result = profile_vision(encode, prepared)
        prof.step()
```

导出结束后，在输出目录的 `ASCEND_PROFILER_OUTPUT` 下找到时间线和任务表。打开时间线，搜索 `vision_encode`，检查该标记内能找到视觉注意力和投影任务。如果只剩一次取缓存的操作，先检查图片是否命中向量缓存。

这段代码演示采集边界。原实验在每个有效周期中按旧版三次、新版三次执行，共留下六个标记。采集时使用的同步会改变流水线重叠，测服务吞吐前要移除这些额外的同步并关闭 profiler。

</details>

换到其他多模态问题，先用一条请求确认慢在哪一段。相同图片第二次仍慢，可以检查[预处理缓存和视觉向量缓存](https://github.com/AkiYangDev/sglang/issues/58)。视觉编码已经很快，首段文字却迟迟没有返回，就把计时范围延伸到排队、语言模型预填充和流式返回。确认慢请求确实在重新算图后，再放大同一条设备流上的一组算子，逐步核对输入、输出和重复次数。
