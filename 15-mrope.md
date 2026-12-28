# Qwen3-VL 的图文位置编码与续写坐标

把一张两行三列的表格交给模型，问它“左下角是什么”。假设每个单元格正好对应一个视觉位置。图片排成一串送进去以后，第一行最右边和第二行最左边挨在一起。看序列，它们只差一步。看原图，它们隔了一行、两列。

等模型开始写答案，还有个容易看错的数字。提示词一共占了 **10 个位置**。第一个输出再送回模型时，序列下标是 **10**，注意力计算用的坐标却是 **7**。下面从换行的那一格开始，把这两个数分别算出来。

> 下面用 Qwen3-VL 的位置规则，直接给出预处理后的网格。为了方便逐格核对，省掉真实对话模板和大部分文字。图里的格子代表视觉特征，实际模型不会预先把表格切成六个语义单元。

## 1. 一张图里的六个位置

我们给图片前后各留两个位置。下标从 0 开始，0 是文字，1 是图片开始标记，2 到 7 是六个格子，8 是结束标记，9 是后面的文字。这里的“下标”只管顺序，和某个字在词表中的编号无关。

![两行三列的图与序列下标对照，第 5 个下标换行](plates/lab-grid.png)

先看左边。右上角的下标是 4，左下角是 5。再读右边对应的两行。

| 序列下标 | 时间 T | 行 H | 列 W |
| --- | --- | --- | --- |
| 4 | 2 | 2 | 4 |
| 5 | 2 | 3 | 2 |
| 两者之差，后减前 | 0 | +1 | −2 |

三个坐标告诉模型，两格处在同一时刻，往下走了一行，往左退了两列。还可以对照 2 和 5。它们在序列里差 3，空间上就在同一列，上下相邻。

这里的 T 是位置编号，静态图里各格共用一个值。它之所以等于 2，是因为前面的文字和开始标记已经用过 0、1。图片从 2 起算，行和列也从 2 起算。

## 2. 注意力里的距离与旋转角度

注意力计算里，每个位置都会生成一组用于查询的数 Query，以及供其他位置匹配的数 Key。两组数的匹配程度是决定关注哪些内容的因素之一。旋转位置编码（RoPE）让这个匹配过程能用到位置间的距离。

可以先把 Query 和 Key 各简化成纸面上的一根箭头。两根箭头原来都朝右，长度都为 1。如果把两根箭头一起转 30 度，它们还是完全同向。如果第一根转 30 度，第二根转 90 度，它们就相差 60 度，点积从 1 降到 0.5。决定这个变化的是两根箭头相对转了多少。

实际计算会把向量分成许多对数字，用不同的频率旋转。多维旋转位置编码（M-RoPE）让其中一些使用时间坐标，一些使用行坐标，另一些使用列坐标。这样，单独一个“序列里相差 1”就不用同时承担上下和左右两种含义了。

<details>
<summary>注意力层源码 · 从三个坐标查到旋转角度</summary>

[SGLang · mrope.py 第 196–212 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/layers/rotary_embedding/mrope.py#L196-L212)

![mrope.py 红框标出第 199 至 204 行，三轴位置用来查找旋转参数](plates/code-16-mrope-196.png)

<details>
<summary>展开源码 · 三轴位置用来查找旋转参数</summary>

```python
)
assert positions.ndim == 1 or positions.ndim == 2

cos_sin = self.cos_sin_cache[positions]
cos, sin = cos_sin.chunk(2, dim=-1)
if positions.ndim == 2:
    assert self.mrope_section
    if self.mrope_interleaved:
        cos = apply_interleaved_rope(cos, self.mrope_section)
        sin = apply_interleaved_rope(sin, self.mrope_section)
    else:
        cos = torch.cat(
            [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
            dim=-1,
        )
        sin = torch.cat(
            [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
```

</details>

第 199 行用位置查出预先准备好的余弦和正弦。对于三轴输入，第 202 行开始根据模型配置组合不同轴的参数。以 [Qwen3-VL-8B 的配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json)为例，`mrope_interleaved` 为真，走交错取值分支。

[紧随其后的两次旋转](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/layers/rotary_embedding/mrope.py#L216-L231)分别作用在 Query 和 Key 上。这里读的是便于理解的原生实现。具体设备可以用融合算子完成同一项工作。箭头例子只解释位置差如何进入计算，注意力权重还取决于实际内容和其他位置的匹配分数。

</details>

## 3. 从图片范围填出三行坐标

SGLang 有一条专门处理图片的路径。它已经知道每张图占提示词的哪一段，也拿到了网格，可以直接填坐标。先核对这两个输入。

[SGLang · qwen_vl.py 第 584–602 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L584-L602)

![qwen_vl.py 红框标出第 591 至 595 行，把闭区间转成左闭右开区间](plates/code-16-qwen_vl-584.png)

<details>
<summary>展开源码 · 把闭区间转成左闭右开区间</summary>

```python
images = []
for item in mm_items:
    if not item.is_image() or not item.offsets or len(item.offsets) != 1:
        return None
    grid = self._as_grid_batch(item.model_specific_data.get("image_grid_thw"))
    if grid is None or grid.shape[0] != 1:
        return None
    start, end = item.offsets[0]
    images.append(((start, end + 1), grid[0].tolist()))

images.sort(key=lambda image: image[0][0])
return get_image_mrope_positions(
    input_len,
    [span for span, _ in images],
    [grid for _, grid in images],
    self._spatial_merge_size,
    dtype,
    device,
)
```

</details>

红框取出图片首尾下标 `(2, 7)`，这里的 7 包含在图里。交给后面的函数时转成 `(2, 8)`，和 Python 的 `[2:8]` 一样，右端不含在内。图片有六个位置。第 594 行把范围和网格绑在一起，按起点排序。多图时，网格也要跟着各自的图片走。

[SGLang · mrope_rope_index.py 第 62–72 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/mrope_rope_index.py#L62-L72)

![mrope_rope_index.py 红框标出第 67 至 71 行，合并空间网格并核对跨度](plates/code-16-mrope_rope_index-62.png)

<details>
<summary>展开源码 · 合并空间网格并核对跨度</summary>

```python
positions = np.empty((3, input_len), dtype=np.int64)
st = next_pos = 0
for (start, end), grid in zip(spans, grids):
    if not st <= start < end <= input_len:
        return None
    t, h, w = (int(x) for x in grid)
    h //= spatial_merge_size
    w //= spatial_merge_size
    if min(t, h, w) <= 0 or t * h * w != end - start:
        return None
```

</details>

传进来的网格为 `[1, 4, 6]`，依次是时间、高、宽。空间合并因子为 2，四个相邻小块合成一个视觉位置，于是高从 4 变 2，宽从 6 变 3。第 70 行核对 `1 × 2 × 3 = 8 − 2`。如果把前面的闭区间直接传过来，右边就只剩 5，函数返回 `None`。

在[调用处](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L1544-L1568)，`None` 会让处理器尝试通用的位置计算。一次回退只说明这条简化路径没法按现有信息填表，具体输入是否有效还得继续看。

[SGLang · mrope_rope_index.py 第 73–81 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/mrope_rope_index.py#L73-L81)

![mrope_rope_index.py 红框标出第 76 至 80 行，每个图像位置对应时间、行和列](plates/code-16-mrope_rope_index-73.png)

<details>
<summary>展开源码 · 每个图像位置对应时间、行和列</summary>

```python
if start > st:
    positions[:, st:start] = np.arange(next_pos, next_pos + start - st)
    next_pos += start - st
image = positions[:, start:end].reshape(3, t, h, w)
image[0] = np.arange(next_pos, next_pos + t)[:, None, None]
image[1] = np.arange(next_pos, next_pos + h)[None, :, None]
image[2] = np.arange(next_pos, next_pos + w)
next_pos += max(t, h, w)
st = end
```

</details>

这九行里有两个计数器。`st` 指向序列下一处要写的下标，`next_pos` 记下一段的起始坐标。图片之前两者都是 2。

第 76 行把六个位置临时看成一张两行三列的表。第 77 到 79 行分别填时间、行、列。时间全填 2，行号每三个位置换一次，列号每换一行就从 2 重新开始。第 80 行只往前走最长一条轴的长度，也就是 `max(1, 2, 3) = 3`。此时 `next_pos` 到了 5，`st` 已经到了 8。

![从下标 0 到 11 的三行坐标，浅蓝区为图片，末尾两列为续写](plates/lab-axes.png)

沿下标 7 到 8 看，上一格坐标是 `(2, 3, 4)`，图后结束标记统一从最大值加一，也就是 `(5, 5, 5)` 开始。下标 9 的文字继续用 `(6, 6, 6)`。这样文字部分三个轴又同步了。

## 4. 续写时，下标 10 对应坐标 7

[SGLang · mrope_rope_index.py 第 83–90 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/mrope_rope_index.py#L83-L90)

![mrope_rope_index.py 红框标出第 88 至 90 行，计算图后文本继续使用的偏移](plates/code-16-mrope_rope_index-83.png)

<details>
<summary>展开源码 · 计算图后文本继续使用的偏移</summary>

```python
if st < input_len:
    positions[:, st:] = np.arange(next_pos, next_pos + input_len - st)
mrope_positions = (
    torch.from_numpy(positions).to(dtype=dtype, device=device).unsqueeze(1)
)
# Trailing text advances the position and token index equally.
delta = torch.tensor([[next_pos - st]], dtype=dtype, device=device)
return mrope_positions, delta
```

</details>

红框只存一个差值 `delta = next_pos − st = 5 − 8 = −3`。在图后面继续加文字，下标和坐标每次各加 1，差值一直是 −3。即使再追加一百个字，只要中间没有新图，这个差值也不变。

<details>
<summary>通用路径的验算 · 从最后一列倒推偏移</summary>

[SGLang · mrope_rope_index.py 第 237–253 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/mrope_rope_index.py#L237-L253)

![mrope_rope_index.py 红框标出第 245 至 249 行，通用路径按最大坐标和序列长度求差](plates/code-16-mrope_rope_index-237.png)

<details>
<summary>展开源码 · 通用路径按最大坐标和序列长度求差</summary>

```python
    if st < len(input_tokens):
        st_idx = (
            llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
        )
        text_len = len(input_tokens) - st
        llm_pos_ids_list.append(
            torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
        )
    llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
    position_ids[..., i, :] = llm_positions.to(position_ids.device)
    mrope_position_deltas.append(
        llm_positions.max() + 1 - len(total_input_ids[i])
    )
mrope_position_deltas = torch.tensor(
    mrope_position_deltas, device=input_ids.device
).unsqueeze(1)
return position_ids, mrope_position_deltas
```

</details>

通用实现扫描输入得到完整坐标表，再用 `最大坐标 + 1 − 输入长度`。上图只取前十列，最大坐标是 6，所以 `6 + 1 − 10 = −3`。两边得到相同的结果，但如果只对比这一个数，仍然可能漏掉行列颠倒的错误。

</details>

模型读完十个位置后选出第一个输出。为了继续预测第二个输出，它要把刚选出的那个 token 也读进去。此刻序列长度是 11，末尾下标是 10。

[SGLang · forward_batch_info.py 第 1756–1769 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/model_executor/forward_batch_info.py#L1756-L1769)

![forward_batch_info.py 红框标出第 1764 至 1768 行，续写时把当前长度转换为坐标](plates/code-16-forward_batch_info-1756.png)

<details>
<summary>展开源码 · 续写时把当前长度转换为坐标</summary>

```python
if (
    mm_input.mrope_positions is not None
    and mm_input.mrope_positions.shape[1] >= seq_len
):
    pos = mm_input.mrope_positions[:, seq_len - 1 : seq_len]
    return pos

# doing below compute on cpu to avoid frequent small kernels
if mm_input.mrope_position_delta_repeated_cache is None:
    mm_input.mrope_position_delta_repeated_cache = (
        (mm_input.mrope_position_delta - 1).flatten().unsqueeze(0).repeat(3, 1)
    )
mrope_positions = mm_input.mrope_position_delta_repeated_cache + seq_len
return mrope_positions
```

</details>

红框预先算了 `delta − 1`，展开到三个轴。调用时再加当前长度，得到 `11 + (−3 − 1) = 7`。下一次长度变成 12，坐标就是 8。第 1756 行还保留了直接读取预先算好坐标的分支。这里讨论的是普通文字续写，已越过预先准备的输入坐标表。

**下标 10 仍然是一个新位置。** 坐标 7 只决定旋转参数。不能用这个数去覆盖序列中下标 7 的内容，也不能因为偏移为 −3 就把输入 KV 少算三个位置。

<details>
<summary>同一批里有图片和纯文字两条请求</summary>

[SGLang · forward_batch_info.py 第 1821–1835 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/model_executor/forward_batch_info.py#L1821-L1835)

![forward_batch_info.py 红框标出第 1832 至 1834 行，整批请求各用各的偏移](plates/code-16-forward_batch_info-1821.png)

<details>
<summary>展开源码 · 整批请求各用各的偏移</summary>

```python
if not has_precomputed_mrope and not has_explicit_positions:
    # Device-resident deltas avoid a host sync that stalls overlap scheduling.
    device = model_runner.device
    deltas_list = [
        (
            mm.get_mrope_position_delta_on_device(device)
            if mm is not None
            else torch.zeros(1, dtype=torch.int64, device=device)
        )
        for mm in mm_inputs
    ]
    deltas = deltas_list[0] if batch_size == 1 else torch.cat(deltas_list)
    positions_1d = (deltas - 1) + seq_lens_int64
    self.mrope_positions = positions_1d.unsqueeze(0).repeat(3, 1)
    return
```

</details>

在这个批量分支里，纯文字请求的偏移取 0，带图请求取自己的偏移。假设两条当前长度都是 11，下标都为 10。按图文、纯文字的顺序排列，红框计算的结果为 `[7, 10]`，再把这一行复制到三个轴。若单条测试正确、混批才出错，值得把请求编号、当前长度、各自偏移放在同一行打印，检查重排前后能否对应。

</details>

## 5. 把横图改成竖图做一次对照

把两行三列改成三行两列。位置总数仍是 6，最长边仍为 3，偏移同为 −3。不同的是，下标 4 已经换行了。对照原图的 `(2, 2, 4)`，竖图这里应为 `(2, 3, 2)`。**输入长度、偏移和后续的文字坐标全都相同，图内坐标仍可能不同。**

这是本次 CPU 运行的完整输出。脚本对每个有效例子都调用了直接填表和通用计算两条路径，逐元素对照完整坐标，再检查两步续写。

```text
[(2, 3)] length 10 delta -3 next [7, 8]
T 0 1 2 2 2 2 2 2 5 6
H 0 1 2 2 2 3 3 3 5 6
W 0 1 2 3 4 2 3 4 5 6
[(3, 2)] length 10 delta -3 next [7, 8]
same offset, different positions: True
[(1, 6)] length 10 delta 0 next [10, 11]
[(2, 3), (3, 2)] length 19 delta -6 next [13, 14]
[(16, 16), (8, 32)] length 544 delta -464 next [80, 81]
short span: fallback, all five valid cases match the general path
```

先看两组特殊输入。

- `(1, 6)` 是一条很长的横条。六个位置沿最长轴走了六步，偏移恰好为零。凭零偏移判断请求里没有图片，会错过这类输入。
- 长度为 19 的那一组有两张图片，各自让坐标少走三步，偏移累计为 −6。脚本为第二张图加了开始标记、六个位置、结束标记和一个文字位置，因此总长为 19，下一步坐标是 13。

## 6. 两张仪表照片的续写坐标

把六格表换成[分离部署一文](https://github.com/AkiYangDev/sglang/issues/68)里的两张照片。近照 A 合并后是 16 行 16 列，全景 B 是 8 行 32 列。两张图各占 256 个位置，另有 32 个文字和边界位置，共 544 个。上面日志的最后一组网格就来自这里。

| 输入片段 | 序列增加的位置 | 三轴重新对齐时，起点向前走了几步 |
| --- | ---: | ---: |
| 图片 A | 256 | 16 |
| 图片 B | 256 | 32 |
| 文字和边界 | 32 | 32 |
| 合计 | **544** | **80** |

也可以逐张算偏移。A 贡献 `16 − 256 = −240`，B 贡献 `32 − 256 = −224`。合起来是 −464。第一个输出的下标为 544，加上偏移就是 `544 − 464 = 80`，再下一个是 81。日志中的 `next [80, 81]` 是两次调用续写位置函数的结果。

按先后顺序逐段验算时，A 从下标 5、坐标 5 开始。B 的序列下标是 266，此时只经过 A，坐标为 `266 − 240 = 26`。如果在 B 开头就把两张图的偏移全扣掉，得到负坐标，说明把整段输入结束时的差值提前用了。

如果读图结果不对，可以从第一个不一致的格子往前查。只在换行处开始不同，优先查高宽顺序和合并因子。整张图都平移一格，先核对开始标记和区间端点。图内完全一致，生成时才差 1，核对传给续写函数的是当前长度还是末尾下标。

### 在本机复现五组网格

把 [lab.py](media-lab/lab.py) 和 [sglang-source.zip](media-lab/sglang-source.zip) 放进同一个空目录，保留压缩包原样。脚本校验摘要后载入 [SGLang `f85f186`](https://github.com/sgl-project/sglang/commit/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6) 的相关函数。正文截图取自标注的 GitHub 源文件，红框是阅读标记。

本次运行使用 Windows、Python 3.12.14 和 CPU 版 PyTorch。下面给出 Linux 下的环境准备和运行命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.4
python lab.py positions
```

这个实验覆盖坐标生成和续写位置，没有执行注意力或评估模型读表的准确率。脚本中的 `short span` 会故意把六格图的范围少写一格。看到 `fallback` 说明简化路径按预期拒绝了这个范围。
