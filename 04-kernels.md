# [设计文档 4/4] DeepSeek V4.1 视觉算子的实现与 BF16 精度边界｜sgl-kernel-npu #1291

给门控乘法输入 −2 和 5，原始实现和这次提交的融合算子都得到 **−1.1875**。如果把中间那次舍入推迟到乘法之后，就会得到 **−1.1953125**。两个结果相差 0.0078125，恰好是这个区间内相邻两个 BF16 数之间的距离。

原模型在第一步算完后，把结果存成较低精度，再拿它去乘 5。融合后的程序可以省去写出、读回这个中间值的操作，但要想和原模型逐项对上，仍得在同一个位置舍入。

先用一位小数理解舍入，再把 −2 和 5 代入真实计算。后面再看相同的精度约束怎样影响图像位置编码、归一化和像素缩放。

[概念入门](00-introduction.md)　·　[图像输入与拼接](01-inputs.md)　·　[多图与多卡并行](02-parallel.md)　·　[融合与图回放](03-graphs.md)　·　视觉算子与精度

---

## 1　先用十进制看一次舍入

假设每次存数时只留一位小数。先算 0.26，再乘 5。

| 中间怎么存 | 乘以 5 | 最后保留一位小数 |
| --- | --- | --- |
| 先保存成 0.3 | 0.3 × 5 | 1.5 |
| 暂时保留 0.26 | 0.26 × 5 | 1.3 |

保留 0.26 算出来的结果更接近精确乘积。如果任务是重现第一行的程序，就要保留 0.3 这个中间结果。设备上的小数用二进制存储，同样会遇到这个问题。

**精度。** BF16 每个数占 2 字节，FP32 占 4 字节。前者在同一区间能表示的数更稀疏。把 FP32 写回 BF16 时要舍入。两个相邻 BF16 数正中间的值，按就近舍入、正中取偶的规则决定去向。uint8 表示 0 到 255 的像素字节。

## 2　把 −2 和 5 代入视觉模型的门控乘法

视觉模型对每个位置做更新时，有一步要把两组数按列相乘。一组叫 gate，它先经过一个函数 SiLU，决定另一组 up 会怎样被缩放。只看其中一列，取 gate = −2、up = 5。

`SiLU(g) = g / (1 + exp(−g))`。把 −2 代进去，分母是 1 + exp(2)，约为 8.389。用计算器算出第一行，接下来只需比较两列。

| 步骤 | 保留原顺序 | 推迟到最后才舍入 |
| --- | ---: | ---: |
| 计算 SiLU(−2) | 约 −0.23840584 | 约 −0.23840584 |
| 送入乘法的值 | −0.23828125 | 约 −0.23840584 |
| 乘以 5 | −1.19140625 | 约 −1.1920292 |
| 输出 BF16 | −1.1875 | −1.1953125 |

两个候选值的中点是 (−1.1875 − 1.1953125) ÷ 2 = −1.19140625。左侧乘积正好在中点，按末位取偶得到 −1.1875。右侧多保留的那一点精度让结果越过了中点。融合实现可以让中间值留在片上，但必须保留 SiLU 结束时那次 BF16 舍入。

可以用 [`test_silu_rounds_before_multiply`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/tests/python/operators/multimodal/test_vision.py#L115-L125) 检查这个差异。这个测试还会先确认错误写法确实和参考不同，避免构造了一个两种实现都能通过的样例。

## 3　从一对数扩展到整张图

把许多位置的一行行数字排在一起，得到一个多维数组，代码里叫张量。对这些数据执行的一项具体运算叫算子。SGLang 组织调用，sgl-kernel-npu 提供设备实现。一个头可以理解成独立进行的一组注意力计算。

**形状。** T 是本次处理的行数，H 是头数，D 是每个头的宽度，C = H × D 是一行的总宽度。例子里取 H = 16、D = 64，C = 1,024。`[T, H, D]` 表示 T 个位置，每个位置分成 H 个头，每头 D 个数。按行分片会改变本卡的 T，按头分工会改变本卡的 H。每个头的宽度 D 由模型决定。这里的 D 和输入篇用来表示语言模型隐藏宽度的 D 含义不同。

第 2 节的门控乘法一次处理 T 行，每行左半部分有 M 个 gate，右半部分有 M 个 up。输入形状是 `[T, 2M]`，按列相乘后是 `[T, M]`。1214 常用 M = 2,816。

**存储。** `out=` 表示输出写到调用者准备的缓冲区。连续张量可以按一段规则地址读写。一个切片即使形状正确，也可能有间隔。把输出和输入放在同一块内存又是另一个问题，只有接口明确允许的别名关系才可以使用。可选的 `out` 允许门控乘法直接写进一段连续区域，目标与输入应分离。

### 旋转位置编码把行列坐标带进注意力

照片左上和右下都可能出现同一块红色。为了让模型区分位置，旋转位置编码会按坐标改变查询 Q 和键 K 的方向。两者决定匹配程度，值 V 提供要取回的内容，V 自身不做旋转。

![Q 和 K 的每个头都将下标 0 与 32 配对。示例中，向量从 (3, 4) 逆时针旋转到 (−4, 3)。V 保持原值。](plates/04a.png)

*上面一条横带是一行投影结果。红色短格标出 Q 的第一个头。左下看哪些数配对，右下看这对数旋转后落在哪里。*

完整投影的形状是 `[T, 3 × H × D]`。代入本例，一行 3,072 个 BF16 数，前 1,024 个属于 Q，中间是 K，最后是 V。输出是三个连续的 `[T, H, D]` 张量。只需要远端 K、V 的路径也可以给 `[T, 2 × H × D]`，这时只旋转 K，最后一段始终原样写入 V。

每头 64 维时，把 0 到 31 和 32 到 63 配对。同一小块、同一个头里，第 0 维与第 32 维是一对，第 1 维与第 33 维是一对。将对应的一对值记为 a、b，读取该位置的余弦 c 和正弦 s。

```text
左侧输出 = a × c − b × s
右侧输出 = b × c + a × s
```

若 a = 3、b = 4，角度为 90°，则 c = 0、s = 1，输出为 −4 和 3。长度仍是 5。实际角度来自对应网格的位置表，各维度对可以不同。接口接受 `[T, D/2]` 和 `[T, D]` 的 FP32 表，两张表形状相同，只读取所需的前半宽。旋转在 FP32 计算，输出转回 BF16。

### 为什么有两种分块大小

NPU 上每个程序一次处理一小块数据。行多可以摊薄重复开销，也会占用更多片上空间。910C 完整 QKV 路径把每份投影的工作块限制在 4,096 个元素。宽度 1,024 时一次 4 行，宽度 512 时一次 8 行。KV 模式维持 8 行。最后一块不足整块时用有效行条件保护读写。这个限制针对单个工作块，完整输入仍可有几千行。

对应 [`split_qkv_rope`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/operators/multimodal/vision.py#L78-L102) 和 [`_split_rotary_kernel`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L63-L116)。

## 4　归一化时，两种设备保留了不同的步骤

视觉编码器重复执行的单元叫视觉块。它在归一化（RMSNorm）前后要保留两份数据。把新算出的分支结果加回主干，得到残差 r。再按每行的均方调节尺度，给后面的投影使用。下一步既需要残差原值，也需要归一化结果，所以接口要保留两份输出。

```text
r          = BF16(x + branch)
mean_sq    = mean(FP32(r)²，沿最后一维)
scale      = 1 / sqrt(mean_sq + eps)
normalized = BF16((FP32(r) × scale) × weight)
```

举个两列的数学例子。若这一行 r 为 `[3, 4]`，平方后为 `[9, 16]`，均方是 12.5。暂时忽略很小的 eps，权重设为 1，写回前约为 `[0.8485, 1.1314]`。按上式转成 BF16 后，实际能保存的是 `[0.84765625, 1.1328125]`。正式接口使用正的 FP32 常规数 eps，防止全零输入时分母为零。注意均方是先平方再平均，不能改成先平均再平方。

![910C 在片上完成行归约，950DT 保留原生均值，两条路径再共用缩放与舍入。](plates/04b.png)

*红括号标出每次调用负责的步骤。左边一次做完，右边把中间的均值留给原生实现。两列用同一行输入，方便逐步对照。*

### 4.1　Ascend 910C

当前验证范围内，`add_rmsnorm` 的片上逐行归约可以匹配原生均值。一次程序读 x 和 branch，写回舍入后的 BF16 残差，同时用它在片上算平方、均值、缩放和加权输出。省去把整张 FP32 平方矩阵写到全局内存再读回的步骤。

以 1,564 行、每行 1,024 列为例，一份 FP32 平方矩阵有 `1564 × 1024 × 4 = 6,406,144` 字节，约 6.11 MiB。这个数说明临时张量有多大。硬件缓存、访问合并和其他操作还会影响真实带宽与峰值显存。

### 4.2　Ascend 950DT

浮点加法受运算顺序影响。比如在有限精度下，先把一个很小的数加到一个很大的数上，小量可能被舍掉。把一整行分几组相加、再合并各组，可能得到略有差别的均值。布局改变还可能影响设备选择哪种归约方法。

这个版本让调用方按原图布局完成原生均值。`add_residual_square` 先产生 BF16 残差与 FP32 平方，SGLang 调原生 `mean`，`rmsnorm_from_mean_square` 接受 `[T, 1]` 的均方和 `[C]` 的 FP32 权重完成归一化。两条路径共用 [`_apply_rmsnorm`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L166-L179)，前半段各自控制怎样求均值。

<details>
<summary>实现细节 · 倒数修正和允许原地更新的内存范围</summary>

### 4.3　倒数也会影响最后一位

直接写 `1 / sqrt(v)`，中间的除法近似会留下微小误差。内核先算根和初始倒数，用融合乘加计算剩余误差，再做一次修正。若初值是 y、根是 s，修正形式为 `y + y × (1 − s × y)`。实现还处理正好落在舍入边界附近的情况，以及有限 BF16 输入平方后溢出为 FP32 无穷大的情况。

即便最后只输出 BF16，靠近两个可表示值中点时，FP32 中间量很小的变化也能改变答案。对应 [`test_reciprocal_at_bf16_midpoint`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/tests/python/operators/multimodal/test_vision.py#L223-L237)。排查这种误差，建议逐项比较残差、均方、缩放和最终输出，找到第一次出现差异的位置。

### 4.4　允许覆盖哪块内存

`add_residual_square` 和 `add_rmsnorm` 的第一个输出可以恰好就是 x。每个程序读取并更新自己负责的行，不会再读取另一程序已改写的同一行。从第二次残差更新起，这允许框架继续使用原缓冲区。`out[0] is x` 这个特例不延伸到任意错位重叠的视图，也不表示另一个输出能覆盖输入。

</details>

## 5　从模型内部回到搬运和缩放

### 分组转置

假设张量形状为 `[2, 3, C]`，第一维按目标进程分组，第二维是行。`transpose_vision_groups` 将它写成连续的 `[3, 2, C]`，使得 `out[j, i, :] = x[i, j, :]`。普通 `transpose` 可以只改步长，后续通信想要的却是另一种连续排列。把数据直接写进最终缓冲区，省去先转成连续临时张量、再复制到目标区域的工作。真正的跨卡交换仍由 SGLang 调用通信库完成。

### 字节重采样

`resample_rows_u8` 接受二维像素矩阵和两张等形的 int32 表。表的每列对应一条输出行，每个采样点提供源行号和定点权重。越界行号夹到边界，有符号权重允许双三次滤波使用负系数。

为便于手算，假设只用 2 个二进制位表示小数，整数 1 和 3 表示 1/4 和 3/4。取两个像素 10 和 20，计算 `(10 × 1 + 20 × 3 + 2) >> 2 = 18`。这里的右移 2 位相当于把非负整数除以 4 再向下取整。两个像素加权得到 17.5，加 2 再右移，相当于先加 0.5 再取整，结果就是 18。最后把结果限制到 0 至 255。这版 SGLang 的 PIL 兼容滤波使用 22 位小数，调用方要保证累加器不超出 int32 范围。只有进入[910C 的设备缩放路径](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L307-L335)，打开融合且算子可用时，才会用到这里的行重采样算子。已经在 CPU 上缩放完的图片不再走这一步。横向和纵向分别处理，每一遍都执行舍入及饱和，合并成最后一次舍入可能改变像素。

## 6　残差更新少发起 128 次，整条视觉路径省了 1.60 ms

历史 Ascend 910C 四卡张量并行（TP4）对照使用一张 574 × 424 JPEG。两侧加载相同算子包，只改变上层归一化调用路径。视觉塔每块有两次残差更新，32 个块共 64 次。拆分路径每次需要平方、均值、缩放三个阶段，共 192 次发起。融合后是 64 次。开头的输入归一化仍然存在。

| 观察范围 | 拆分执行 | 融合执行 |
| --- | ---: | ---: |
| 32 个块的残差更新发起数 | 192 | 64 |
| 融合内核外的均值归约次数 | 65 | 1 |
| 归一化相关任务耗时之和的中位数 | 1.952 ms | 0.558 ms |
| JPEG 字节到同步完成图像向量，P50 | 19.01 ms | 17.41 ms |

从用户发来的 JPEG 读到完整图像向量，这段耗时由 19.01 ms 降到 17.41 ms，少了 1.60 ms，约 8.4%。这段时间还包含解码、其他视觉层和对齐，后面的语言模型生成则没有计入。

前三行来自编号为 0 的工作进程（rank 0），两种方案各采集了 3 段性能记录（profiling）。最后一行是关闭 profiler 后按 A、B、B、A 顺序交替测量，各侧预热后 14 个样本，2 个图槽位，禁用图像向量复用。任务耗时之和和整条路径的墙钟耗时来自不同测量窗口，不能把它们直接相减来推算其他阶段。可查阅[逐次样本、profiling 数据与复核脚本](https://github.com/AkiYangDev/sglang/tree/6e1296b39614beac8128bdd16b1309d1307ff261/residual-norm)。

<details>
<summary>想一想 · 把 SiLU 的中间结果写入 BF16，再转回 FP32，能找回舍掉的小数吗？</summary>

不能。−0.23828125 转回 FP32 仍是 −0.23828125。先舍入再升精度和始终保留高精度，乘以 5 后，一个结果恰好在中点，另一个更靠近 −1.1953125。

</details>

## 源码精读

[**sgl-kernel-npu #1291**](https://github.com/sgl-project/sgl-kernel-npu/pull/1291)　·　[源码版本 `ae9cf84388`](https://github.com/sgl-project/sgl-kernel-npu/commit/ae9cf84388a81059da9d9c3d589f786c38741bd0)

算子在独立仓库注册。[SGLang #62103](https://github.com/sgl-project/sglang/pull/62103) 负责在适用的设备和布局上调用。

### 门控乘法里两次类型转换各自负责什么

第 2 节表格中“保留原顺序”这一列的两次舍入，分别发生在 SiLU 结束后和乘法结束后。

[vision.py 第 142–156 行](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L142-L156)

![GitHub 源码，红框圈出第 149 至 151 行。门控乘法里两次类型转换各自负责什么。](plates/code-4-triton-142.png)

- 第 142 至 145 行为每个小块计算行列和有效范围。`2 * WIDTH` 是输入一整行的长度。第 146、147 行相隔一个 `WIDTH` 读取同一位置的 gate 与 up。
- 第 149 行直接写出 SiLU 公式，末尾的 `.to(tl.bfloat16)` 决定了上例中的第一次舍入。第 150 行重新转为 FP32 并不会把已经舍掉的那部分找回来。
- 第 151 行用输出宽度 `WIDTH` 计算写入地址，将乘积转回 BF16。`valid` 屏蔽越过实际行数和列数的尾部元素。

<details>
<summary>展开红框内的代码（第 149–151 行）</summary>

```python
act = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
result = act.to(tl.float32) * up
tl.store(out + row[:, None] * WIDTH + col[None, :], result.to(tl.bfloat16), valid)
```

</details>

### 残差更新为何先写 BF16 再继续计算

第 4 节的残差要走两条路，保留原值和计算均方都从同一个 BF16 值出发。

[vision.py 第 194–204 行](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L194-L204)

![GitHub 源码，红框圈出第 200 至 202 行。残差更新为何先写 BF16 再继续计算。](plates/code-4-triton-194.png)

- 第 197、198 行在写入前读出两份输入，转为 FP32 做加法。第 200 行随即转回 BF16，固定下一步要看到的残差。
- 第 201 行把这一份结果交给后续残差连接。第 202 行把**同一份已经舍入的值**转为 FP32 返回，供求平方使用。这样后面两个使用者看到的基础数值相同。
- 若先拿未舍入的和算平方，最后才保存 BF16 残差，归一化的分母和分子就来自两套精度不同的基础值。这类差异可以跨层累积。

<details>
<summary>展开红框内的代码（第 200–202 行）</summary>

```python
summed = (a + b).to(tl.bfloat16)
tl.store(residual + idx, summed, valid[:, None])
return summed.to(tl.float32)
```

</details>

### 如何一次处理一段连续像素

第 5 节的两个像素算出 18。下面把同样的计算扩展到一整段列。

[vision.py 第 365–379 行](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L365-L379)

![GitHub 源码，红框圈出第 368 至 376 行。如何一次处理一段连续像素。](plates/code-4-triton-365.png)

- 第 365 至 367 行确定这次处理哪一条输出行、行内哪些列有效。第 368 行直接用舍入偏置初始化累加器。本例 2 位小数时起始值为 2。
- 第 370 至 375 行的 `tap` 表示一次采样。当前输出行的源行号和权重只取一次，可以同时作用于这一段连续的列。`offset = tap × rows + row` 对应形状为“采样点数 × 输出行数”的表。
- 第 376 行在所有采样结束后一次右移并截到 0 至 255。第 377 行才转为字节。若把截断挪到循环中，带负系数的滤波器会丢失本可在后续相加时抵消的部分。

<details>
<summary>展开红框内的代码（第 368–376 行）</summary>

```python
acc = tl.full((COLUMNS,), 1 << (BITS - 1), tl.int32)
# Load each source index and coefficient once for the entire segment.
for tap in range(taps):
    offset = tap * rows + row
    source = tl.minimum(tl.maximum(tl.load(indices + offset), 0), height - 1)
    weight = tl.load(weights + offset)
    pixels = tl.load(x + source * width + cols, valid, other=0)
    acc = acc + pixels.to(tl.int32) * weight
result = tl.minimum(tl.maximum(acc >> BITS, 0), 255)
```

</details>

## 七个接口和支持设备速查

| 接口 | 做什么 | 支持范围 |
| --- | --- | --- |
| `split_qkv_rope` | 拆出投影，为 Q、K 加旋转位置编码，复制 V | 910C、950DT |
| `packed_silu_mul` | 从同一次投影中读取 gate 与 up，计算门控乘法 | 910C、950DT |
| `add_residual_square` | 残差相加，保留舍入后的值和它的平方 | 910C、950DT |
| `rmsnorm_from_mean_square` | 使用调用方给出的均方做归一化 | 910C、950DT |
| `add_rmsnorm` | 一次调用完成残差更新、均方和归一化 | 910C |
| `transpose_vision_groups` | 将分组数据的前两个轴对调并写入指定布局 | 910C |
| `resample_rows_u8` | 使用有符号定点滤波系数重采样字节像素 | 910C |

源码中的 `ARCH22` 和 `ARCH35` 分别对应这两条设备实现使用的架构代号。某项只在 910C 注册，表示这个版本没有在 950DT 暴露同一实现。框架可在另一条路径完成对应的功能。

## 从调用入口跟到实现

| 想确认的事 | 看哪里 |
| --- | --- |
| 哪些类型、形状和输出布局可用 | [`_check_input`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/operators/multimodal/vision.py#L45-L54)，再看各个公开接口的参数检查 |
| 一份不依赖 Triton 细节的数学参考 | [`add_rmsnorm`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/multimodal/vision.py#L39-L44) 和 [`resample_rows_u8`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/multimodal/vision.py#L51-L57) |
| 不同图片长度为什么不用每次重新编译 | [`_launcher`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py#L32-L43)，缓存按内核、设备、编译常量区分，行数和地址偏移保持动态 |
| 服务侧何时绑定实现 | [`vision_execution`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L686-L719) 先检查设备和布局，[`forward_vision_blocks`](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L343-L425) 在层内复用已绑定实现 |
| 哪些输入可以原地复用 | [`test_residual_reuses_input`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/tests/python/operators/multimodal/test_vision.py#L148-L159)、[`test_add_rmsnorm_reuses_residual`](https://github.com/sgl-project/sgl-kernel-npu/blob/ae9cf84388a81059da9d9c3d589f786c38741bd0/tests/python/operators/multimodal/test_vision.py#L201-L220) |

同一个内核被不同图片调用，复用的是编译产物。发起网格和每次的张量指针仍由调用传入。这与保存图像 embedding、捕获多个内核的执行图都不同。

## 在算子仓复验

在已安装匹配版本 PyTorch、torch_npu、Triton 与本 PR 算子的 NPU 测试环境中，从 **sgl-kernel-npu 仓库根目录**执行。先检查导入位置，避免仓库文件已更新，解释器仍加载另一个安装目录下的旧 wheel。

```bash
python3 -c 'from sgl_kernel_npu.operators.multimodal import vision; print(vision.__file__)'
test_file=tests/python/operators/multimodal/test_vision.py
python3 -m pytest -q -rs "$test_file" --impl=auto --impl-ref=torch_native --enable-perf=false
python3 -m pytest -q -rs "$test_file" --impl=torch_native --impl-ref=triton --enable-perf=false
```

前一个方向用自动选择的实现对照 PyTorch，后一个方向交换被测与参考角色。当前源码覆盖安装包的正向测试，Ascend 910C 通过 56 项，950DT 通过 39 项、跳过 17 项设备专用用例。SGLang 设备集成测试分别通过 19 和 16 项。反向比较以及单独安装 wheel 的早期结果在 PR 中按版本列出，本次没有把它们计入当前提交的测试数。

遇到失败先判断是算子未注册、编译失败、设备不支持，还是数值不相同。只看模块能否导入无法确认真实设备执行。数值测试至少要包含尾部不足整块、切片起点改变、原地残差更新、旋转表宽度变化和会触发 BF16 舍入差异的输入。

## 把算子放回整条请求

若想确认一次调用究竟省掉了哪一步，回到[融合与图回放](03-graphs.md)的第 5 节。若要判断用户能否更早看到回答，还需要按[概念入门](00-introduction.md)第 6 节的口径测首个输出到达的时间。

---

[概念入门](00-introduction.md)　·　[图像输入与拼接](01-inputs.md)　·　[多图与多卡并行](02-parallel.md)　·　[融合与图回放](03-graphs.md)　·　视觉算子与精度
