# 多模态推理中的动态形状与执行图管理

一张横图和一张竖图，交给语言模型时分别占 **206** 和 **210** 个位置。两张图在视觉编码器里却能共用同一份执行图。

再换一张稍大的横图。它也占 **206** 个位置，这次原来的执行图用不上了。

![甲为34行46列，乙为46行34列，丙为36行48列。前两张的图块数相同，第一张和第三张的语言模型位置数相同。](plates/dyn-sizes.png)

图上有两排数字。上面数的是视觉编码器要处理多少个小块，下面数的是语言模型要接收多少行向量。**执行图录在视觉编码器内部。** 两排数字中，离这个决定更近的是上面一排。要是一次送进去多张图，还得知道每张图从哪一行开始。

本文以 DeepSeek V4.1 Flash 1214 的图片输入为例，读 SGLang [#62103 的 Ascend 实现](https://github.com/sgl-project/sglang/pull/62103)。源码固定在 [8810f7d](https://github.com/sgl-project/sglang/commit/8810f7dbf5d98113bfa089a0dcb817a895cf9dff)。前半篇跟着三张图走一遍，后半篇用 Ascend 950DT 和 Ascend 910C 的逐次耗时，算清预热、录图和后续复用加在一起花了多长时间。设备记录来自这个 PR 的早期版本，文末列了版本和复算方法。

## 1. 一张照片在模型里有两种长度

先看甲。照片经过缩放和补边，画布高 476、宽 644 像素。横竖每 14 个像素切一刀，得到 34 行、46 列小块。每一小块叫一个 patch。

视觉编码器（ViT）把这些小块看成一个序列。一个彩色小块有 14 × 14 × 3 = 588 个数，按行铺开，甲的输入就可以写成 `[1564, 588]`。这对数字叫张量的**形状**。第一维随照片变化，第二维由切块方式决定。换成丙，输入是 `[1728, 588]`。这就是这里说的动态形状。

视觉编码器算完之后，还有两步会改变长度。

### 每个方向各缩小三倍

[SGLang · vision_inputs.py 第 56–67 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L56-L67)

![vision_inputs.py 红框标出第 59 至 63 行，对齐后分别对高和宽向上取整](plates/code-20-vision_inputs-56.png)

<details>
<summary>展开源码 · 对齐后分别对高和宽向上取整</summary>

```python
ratio = model.config.vision_downsample_ratio

def project(x, h, w):
    features = model.aligner(x, h, w)
    return pack_image_span(
        features.to(dtype),
        ceil_div(h, ratio),
        ceil_div(w, ratio),
        model.image_start,
        model.image_newline,
        model.image_end,
    )
```

</details>

第 59 行把视觉特征交给对齐模块 `aligner`，整理成语言模型能接收的向量。第 62、63 行分别算出整理后的高和宽。这里用到的 `ratio` 是 3。`ceil_div` 表示向上取整，边上凑不够三块也留一组。

甲有 34 行。前 33 行凑成 11 组，最后 1 行单独算一组，一共 12 组。46 列同理，得到 16 组。这样留下 12 × 16 = 192 个内容位置。

### 每行末尾再放一个换行向量

[SGLang · vision_inputs.py 第 30–36 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L30-L36)

![vision_inputs.py 红框标出第 34 至 36 行，每行追加换行向量再拼接首尾](plates/code-20-vision_inputs-30.png)

<details>
<summary>展开源码 · 每行追加换行向量再拼接首尾</summary>

```python
    newline: torch.Tensor,
    end: torch.Tensor,
) -> torch.Tensor:
    """Build the complete cached span without device masks or dynamic indexing."""
    grid = features.reshape(height, width, start.numel())
    rows = torch.cat((grid, newline.expand(height, 1, -1)), dim=1)
    return torch.cat((start[None], rows.flatten(0, 1), end[None]))
```

</details>

第 34 行把 192 行特征摆回 12 行、16 列。第 35 行给**每一行**加一个换行向量，12 行就多出 12 个位置。第 36 行按行展开，最前面放一个开始向量，最后放一个结束向量。

| 图片 | 合并后网格 | 内容、换行和首尾 |
| --- | --- | --- |
| 甲　34 × 46 | 12 × 16 | 192 + 12 + 2 = **206** |
| 乙　46 × 34 | 16 × 12 | 192 + 16 + 2 = **210** |
| 丙　36 × 48 | 12 × 16 | 192 + 12 + 2 = **206** |

甲、乙的内容一样多，乙多出来的四个位置全部是换行。甲、丙原本差 164 个图块，向上取整之后却落在相同的网格上。只拿接口返回的输入 token 数去统计视觉形状，容易把应该分开的合在一起，也会把能共用的拆开。

## 2. 执行图记录的那段计算

普通执行（eager）时，CPU 依次准备和提交算子，NPU 按依赖执行。前一篇[对齐了 CPU 和 NPU 的时间线](https://github.com/AkiYangDev/sglang/issues/72)，能看到主机有时来得及提前提交，有时设备做完上一步，下一步还没有准备好。

捕获（capture，也叫录图）把一段计算要执行的任务、任务之间的依赖和读写位置记录下来。回放（replay）时，给约定的输入位置换上这次的数据，再请设备执行整段任务。**第二张照片还要重新算。** 能省下的主要是反复组织和提交这些任务的工作。

把两张内容不同、尺寸一样的照片送进服务，下面三种复用可能同时出现在日志里。

| 已经保存的东西 | 换一张同尺寸照片后 |
| --- | --- |
| 上张照片算好的视觉向量 | 图像内容变了，要为新照片计算 |
| 图块的二维位置表 | 网格相同，可以沿用坐标 |
| 视觉执行图 | 执行条件相同，可以换输入后回放 |

所以要观察执行图，最好选**同形状、不同内容**的照片。反复发送完全相同的文件，服务有机会从[图像向量缓存](https://github.com/AkiYangDev/sglang/issues/58)直接取结果，视觉编码器根本没被调用。

### 进入视觉编码器

[SGLang · vision_tower.py 第 269–285 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L269-L285)

![vision_tower.py 红框标出第 279 至 284 行，进入执行图管理器的条件](plates/code-20-vision_tower-269.png)

<details>
<summary>展开源码 · 进入执行图管理器的条件</summary>

```python
def forward_packed(self, patches, grids):
    """Batch independent images for Ascend TND attention, without padding."""
    grids = tuple(grids)
    sizes = [h * w for h, w in grids]
    if sizes != [x.shape[0] for x in patches]:
        raise ValueError("Each image must contain exactly h * w patches")
    return self._encode(torch.cat(patches), grids).split(sizes)

def _encode(self, patches, grids):
    if (
        self.graph_runner is not None
        and patches.device.type == "npu"
        and not torch.is_grad_enabled()
        and not torch.npu.is_current_stream_capturing()
    ):
        return self.graph_runner.run(self, patches, grids)
    return self._run_blocks(patches, *self.prepare_grids(grids, patches.device))
```

</details>

先看下半段。第 279–282 行检查是否已创建图管理器、输入是否在 NPU 上、是否关掉梯度，以及当前流是否已经在录图。满足这些条件才进入 `run`。其余情况走第 285 行，照常计算视觉特征。

[单图入口](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L239-L242)检查图块数等于高乘宽，然后把这一张图的网格交给 `_encode`。多图走上半段的 `forward_packed`，第 272 行保留每张图各有多少行，第 275 行把图块连起来算，结束后按原长度切开。

图中记录的是本地执行路径里的 `_run_blocks`。[外层调用](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L69-L78)先取得视觉编码结果，才执行第 1 节的对齐和换行。这样就能解释，乙后来多出的四个位置不会改变前面已经录好的计算。

### 查找一份兼容的图

[SGLang · dsv41_vit_graph.py 第 315–325 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L315-L325)

![dsv41_vit_graph.py 红框标出第 323 至 325 行，按逐图长度、张量形状和执行环境查图](plates/code-20-dsv41_vit_graph-315.png)

<details>
<summary>展开源码 · 按逐图长度、张量形状和执行环境查图</summary>

```python
def run(self, tower, patches, grids):
    device = patches.device
    if not self.capacity or patches.shape[0] > self.max_patches:
        return tower._run_blocks(patches, *self.eager_inputs(tower, grids, device))

    stream = torch.npu.current_stream(device)
    # FIA captures cumulative sequence ends. Equal totals with different
    # per-image lengths must never replay the same attention graph.
    lengths = tuple(h * w for h, w in grids)
    key = (device, patches.dtype, tuple(patches.shape), stream.npu_stream, lengths)
    entry = self.graphs.get(key)
```

</details>

查图时，程序把最关键的条件组成一个元组，拿它当字典的键。第 324 行的五项可以分两次读。

先固定**在哪里执行**。`device` 是设备，`stream.npu_stream` 标识设备上执行这些任务的流。同一份输入换了一条流，也会用不同的键去查图。

再看**输入长什么样**。`patches.dtype` 是每个元素的数据类型，`patches.shape` 是整个张量的形状。最后的 `lengths` 按输入顺序列出每张图有几个图块。单图时只有一个数，多图时有多个。

假定设备、数据类型和流都一样，甲与乙的张量形状和逐图长度都是 `[1564, 588]` 和 `(1564,)`。丙变成 `[1728, 588]` 和 `(1728,)`。因此，甲录好的图可以给乙用，丙要另找一份。

## 3. 横图换成竖图时，坐标也要换

甲和乙都有 1,564 行，但第 34 号图块在两张图中的位置不同。从 0 开始编号，甲一排放 46 块，第 34 号还在第一排。乙一排只放 34 块，第 34 号已经换到下一排的开头。

把网格缩小一点，差异更好看清。

![把12个图块分别摆成3行4列和4行3列。编号3在左图位于第一行末尾，在右图位于第二行开头。](plates/dyn-pos.png)

### 行号和列号进了位置表

[SGLang · deepseek_v41_vit.py 第 23–29 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/models/deepseek_v41_vit.py#L23-L29)

![deepseek_v41_vit.py 红框标出第 25 至 27 行，展开行坐标和列坐标](plates/code-20-deepseek_v41_vit-23.png)

<details>
<summary>展开源码 · 展开行坐标和列坐标</summary>

```python
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)
```

</details>

第 25 行构造行号，同一行里的数一样。第 26 行构造列号，每换一行又从 0 开始。第 27 行把两者放在一起，最后按这些坐标算出余弦和正弦两张表。视觉注意力用它们给向量加入位置信息，这种做法叫二维旋转位置编码（RoPE）。

左图第 3 号的坐标是 `(0, 3)`，右图是 `(1, 0)`。如果只替换像素，仍然使用左图那张位置表，计算完全可能正常结束，输出形状也正确，却把新图块放在了旧位置上。

### 第一次录图留下固定的读写位置

[SGLang · dsv41_vit_graph.py 第 291–300 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L291-L300)

![dsv41_vit_graph.py 红框标出第 296 至 299 行，为图块和坐标准备固定存储，再捕获视觉计算](plates/code-20-dsv41_vit_graph-291.png)

<details>
<summary>展开源码 · 为图块和坐标准备固定存储，再捕获视觉计算</summary>

```python
@staticmethod
def _capture(tower, patches, grids, stream, inputs):
    cos, sin, metadata = inputs
    tables = {grids: (cos, sin)}
    # Replay writes into stable buffers, never into the cached tables.
    cos, sin = cos.clone(), sin.clone()
    static = patches.clone(memory_format=torch.contiguous_format)
    with _capture_graph(patches.device, stream) as graph:
        output = tower._run_blocks(static, cos, sin, metadata)
    return _Capture(graph, static, grids, cos, sin, metadata, output, tables)
```

</details>

第 293–296 行为位置表留了两套用途。`tables` 保存以后还能再次取用的原表。`cos.clone()` 和 `sin.clone()` 另外准备一份供执行图读取的工作区。第 297 行也给图块输入留出一块连续的内存。第 298–299 行在这些地址上记录视觉计算。

这样，当乙到来时，可以把乙的坐标写到工作区里，原先保存的甲表不会被改掉。

### 后续请求更新输入并取走结果

[SGLang · dsv41_vit_graph.py 第 332–342 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L332-L342)

![dsv41_vit_graph.py 红框标出第 337 至 342 行，更新当前图块和网格并返回独立结果](plates/code-20-dsv41_vit_graph-332.png)

<details>
<summary>展开源码 · 更新当前图块和网格并返回独立结果</summary>

```python
        return tower._run_blocks(patches, *inputs)
    entry = self._capture(tower, patches, grids, stream, inputs)
    self.graphs[key] = entry
    self._make_room()
else:
    entry.patches.copy_(patches)
    if entry.grids != grids:
        self._switch_grid(tower, entry, grids, stream.npu_stream)
entry.graph.replay()
# Never expose the replay buffer to another image or the embedding cache.
return entry.output.clone()
```

</details>

从第 336 行的 `else` 往下读。第 337 行无论横竖都要写入新图块。第 338 行比较完整网格，发生变化才调 `_switch_grid`。第 340 行开始回放，第 342 行复制一份结果交给调用方。

这里的输出复制很重要。假设甲的结果还在等下游使用，乙的回放已经开始。如果调用方拿着的只是图内部输出区的引用，乙算完就可能把甲覆盖掉。复制之后，两份结果各自有自己的存储。

[SGLang · dsv41_vit_graph.py 第 302–313 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L302-L313)

![dsv41_vit_graph.py 红框标出第 309 至 313 行，把新坐标写入执行图的工作区](plates/code-20-dsv41_vit_graph-302.png)

<details>
<summary>展开源码 · 把新坐标写入执行图的工作区</summary>

```python
def _switch_grid(self, tower, entry, grids, stream_id):
    # Equal-length sequences share attention boundaries, but not 2D RoPE.
    if grids not in entry.tables:
        cos, sin, _ = self._grid_inputs(
            tower, grids, entry.patches.device, stream_id
        )
        entry.tables = {entry.grids: entry.tables[entry.grids], grids: (cos, sin)}
        self._make_room()
    cos, sin = entry.tables[grids]
    entry.cos.copy_(cos)
    entry.sin.copy_(sin)
    entry.grids = grids
```

</details>

再看刚才略过的换表动作。乙第一次出现时，第 304–308 行找乙的表，保留刚用过的甲和新来的乙。第 310–313 行把乙的表写进固定地址，再记下当前网格。

下一张又换回甲，表已经在 `entry.tables` 里，可以跳过重新准备，仍要把甲的表拷回工作区。**省掉算表和省掉拷表是两件事。** 如果下一张仍是乙，外层的网格比较就能省掉整次换表。

## 4. 双图输入中间的分界线

现在一次送两张图。假定两张图确实被打包到一起，比较两组输入。

- X 组是 24 × 32 和 24 × 40，分别有 768 和 960 行。
- Y 组是两张 24 × 36，各有 864 行。

两组拼好都是 `[1728, 588]`，连图片张数都一样。沿着横轴找到第 800 行，就能看出差别。

![X和Y都有1728行。X的第二张图从768开始，Y的第二张图从864开始。第800行分别属于不同图片。](plates/dyn-ends.png)

X 组的第 800 行属于第二张图，可以和第二张图的其他位置一起做注意力。到了 Y 组，第 800 行还属于第一张图。如果把 X 的边界照搬过来，Y 的第一张图末尾会有 96 行被划进第二张图。

[SGLang · vision_tower.py 第 298–308 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L298-L308)

![vision_tower.py 红框标出第 299 至 302 行，按每张图的长度累加边界](plates/code-20-vision_tower-298.png)

<details>
<summary>展开源码 · 按每张图的长度累加边界</summary>

```python
sizes = [h * w for h, w in grids]
ends = list(accumulate(sizes))
# Ascend FIA reads the cumulative ends from the host. Keep the length
# tensors there too, avoiding a device copy and subtraction per grid.
offsets = torch.tensor([0, *ends], dtype=torch.int32, device="cpu")
metadata = vision_attention.prepare_vision_attention_metadata(
    offsets,
    offsets.device if self.uses_ascend_attention else device,
    max_seqlen=max(sizes),
    actual_seq_lengths_cpu=ends,
)
```

</details>

第 298 行先算每张图的长度。第 299 行的 `accumulate` 从左往右累加。对 X 组来说，第一个数是 768，第二个数是 768 + 960 = 1,728。

第 302 行在最前面补一个 0，就得到每段的起止边界。第 307 行把累计终点交给融合注意力算子（FIA）使用。

| 输入 | 执行图键中的长度 | 注意力的累计终点 |
| --- | --- | --- |
| X | `(768, 960)` | `[768, 1728]` |
| Y | `(864, 864)` | `[864, 1728]` |
| X 交换图片顺序 | `(960, 768)` | `[960, 1728]` |
| 一张丙图 | `(1728,)` | `[1728]` |

这四种输入的总行数都一样，却有四套边界。第 2 节的 `lengths` 恰好保留了算出边界需要的信息，连顺序也保留下来。

这也给正确性测试提供了两个互补的用例。横竖图交替，检验位置表是否跟着换。X 和 Y 交替，检验注意力有没有跨图。两组都要把每张图的输出和单独执行时逐一对照，只检查返回的形状查不出这两类错误。

## 5. 图片到达顺序影响执行图复用

录一份图要额外花时间，也要长期保存输入、输出和工作区。一个只出现一次的尺寸，录完就再也用不到。因此图管理器还要决定什么时候值得为它留一个槽位。

### 第三次兼容调用才录图

[SGLang · dsv41_vit_graph.py 第 223–238 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L223-L238)

![dsv41_vit_graph.py 红框标出第 231 至 237 行，槽位、环境和预热次数共同决定录图时机](plates/code-20-dsv41_vit_graph-223.png)

<details>
<summary>展开源码 · 槽位、环境和预热次数共同决定录图时机</summary>

```python
def _record_warmup(self, key):
    self.seen[key] = self.seen.pop(key, 0) + 1
    if len(self.seen) > _WARMUP_KEYS_PER_SLOT * self.capacity:
        self.seen.popitem(last=False)

def _full(self):
    return len(self.graphs) + len(self.shard_graphs) >= self.capacity

def _admit(self, key):
    if self._full() or not _can_capture():
        return False
    if self.seen.get(key, 0) >= _WARMUP_RUNS:
        del self.seen[key]
        return True
    self._record_warmup(key)
    return False
```

</details>

第 228–229 行把本地图和多卡分片图加在一起判断是否已满。还有空间、当前环境也允许捕获时，第 234 行才看这个键以前预热过几次。[本地预热次数是 2](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L12-L21)。

在同一个进程、同一条流上，从空缓存开始，依次输入三张横图甲、一张竖图乙和一张稍大的横图丙。假定两份图都放得下。

| 到达次序 | 发生的事 | 已录图数 |
| --- | --- | ---: |
| 1　甲 | 普通执行，为 1,564 行记一次预热 | 0 |
| 2　甲 | 再普通执行一次 | 0 |
| 3　甲 | 录图，并执行新图 | 1 |
| 4　乙 | 沿用甲的图，切换坐标 | 1 |
| 5　丙 | 为 1,728 行开始预热 | 1 |

注意前两次按键累计，未必需要连续到来。若前两次是甲、乙，第三次再来甲也可以录图。

第三次也会走到 `entry.graph.replay()`。这五次调用里，函数名 `replay` 出现两次，真正省掉重新录图、用上已有记录的是第四次。统计复用率时，把录图当次单独列出来。

预热记录也有上限。第 224–226 行把刚出现过的键移到末尾，超出容量的 8 倍时移走最久未出现的记录。若两次同形状调用之间夹了许多陌生形状，早先的预热次数可能已经丢了。

### 相同的十二张图，换一个顺序

现在只给一个槽位。横图有九张，都是甲的形状。另有三张 48 × 48 的方图。每张内容都不同，十二张都需要进入视觉编码器。

![容量为1的两种输入顺序。先来三张方图，余下九次均普通执行。先来九张横图，其中六次复用。](plates/dyn-order.png)

**方图先来。** 第三张方图占了唯一的槽位，之后再也没有方图。连续来的九张横图都进了第 232 行的“已满”分支，普通执行。整段只有一次录图，后续复用零次。

**横图先来。** 第三张横图录图，接着六张都能复用。最后三张方图普通执行。录图次数仍是一次，后续复用变成六次。

这段本地逻辑不会因为新形状更热门就主动换掉旧图。只看一天里每种形状各出现多少次，会漏掉**谁先达到录图门槛**。要评估容量，至少得保留每个进程收到这些形状的先后顺序。

### 图槽位和位置表各有预算

[SGLang · dsv41_vit_graph.py 第 202–220 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L202-L220)

![dsv41_vit_graph.py 红框标出第 205 至 210 行，以完整网格查位置表并转交给执行图](plates/code-20-dsv41_vit_graph-202.png)

<details>
<summary>展开源码 · 以完整网格查位置表并转交给执行图</summary>

```python
def _grid_inputs(self, tower, grids, device, stream_id, *, eager=False):
    # Only share read-only grid data on its producing stream. A graph takes
    # ownership of its warmup entry, leaving its replay buffers independent.
    key = (device, stream_id, grids)
    if not eager:
        cached = self._eager_grids.pop(key, None)
        if cached is None:
            return tower.prepare_grids(grids, device)
        return cached[0]

    cached = self._eager_grids.get(key)
    if cached is not None:
        self._eager_grids.move_to_end(key)
        return cached[0]

    inputs = tower.prepare_grids(grids, device)
    rows = sum(h * w for h, w in grids)
    if self._make_room(rows):
        self._eager_grids[key] = (inputs, rows)
```

</details>

第 205 行的位置表缓存键保留了完整网格 `grids`，因此甲、乙是两份表。普通执行再次遇到相同网格，第 212–215 行就能取到之前的表。第 206–210 行则在录图或切换网格时把这份表从普通缓存中取出，交给图条目管理。

所以看到位置表命中，仍可能是在普通执行。反过来，乙第一次出现时可以命中执行图，却需要准备新的位置表。

[SGLang · dsv41_vit_graph.py 第 156–170 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L156-L170)

![dsv41_vit_graph.py 红框标出第 161 至 165 行，位置表的份数和总行数限制](plates/code-20-dsv41_vit_graph-156.png)

<details>
<summary>展开源码 · 位置表的份数和总行数限制</summary>

```python
def __init__(self, capacity: int, *, max_patches: int = MAX_GRAPH_PATCHES_910C):
    self.max_patches = max_patches
    self.capacity = max(0, capacity)
    # A local graph can retain two orientations. Eager grids borrow only
    # the unused slots and patch rows from that same budget.
    if self.capacity:
        slots = _GRIDS_PER_GRAPH * self.capacity
        self._grid_limits = slots, slots * max_patches
    else:
        self._grid_limits = _EAGER_GRID_LIMIT, _EAGER_PATCH_LIMIT
    self.graphs = {}
    self.shard_graphs = {}
    self._shard_calls = 0
    self.seen = OrderedDict()
    self._eager_grids = OrderedDict()
```

</details>

第 161–165 行给普通位置表和本地图保留的位置表设定总预算。以 Ascend 910C、容量 2 为例。

- [每个图槽位按两套网格表计](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L31-L39)，合计 4 套，最多 4 × 3,072 = 12,288 个图块行。
- 甲和乙共用一份图，保留两套表，已经用了 2 × 1,564 = 3,128 行。普通缓存还可以使用 2 套、最多 9,160 行，两项限制都要满足。
- 若后续再录图，[预算检查](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L179-L195)会从最久没访问的普通网格开始腾空间。开启本地图后，表的可用空间会随图条目变化。

这里的 9,160 是位置表剩余行数，不能用来判断一张 9,160 行的大图能否录制，更不能直接当成设备剩余显存。

## 6. 从第一张开始算总时间

下面换到设备实测。取出 [#62103 的历史单卡测试](https://github.com/sgl-project/sglang/pull/62103)，比较**只开融合**和**同样开融合，再给两个图槽位**。两边的视觉算子都已经融合，差异里不混入从原生算子切到融合算子的收益。

每种配置先走过八种只出现一次的网格，随后按固定顺序处理 34 × 46、46 × 34、48 × 48，各连续 25 次。三段之间保留图缓存。计时从已在设备上的 BF16 图块开始，到图像向量拼好、设备同步结束。这里直接调用视觉路径，所以同一份输入重复 25 次也会计算 25 次。

### 日志里的第三次调用

这是 [原设备日志节选](shapes/vision.log) 中 Ascend 950DT 的两行。为方便在手机上阅读，耗时列表只保留前五项，单位为毫秒。

```text
fused  (34, 46) 0 10.986
[12.376, 10.873, 11.048, 11.076, 10.992, …]

replay (34, 46) 1 8.2845
[12.478, 10.999, 47.748, 8.393, 8.023, …]
```

`fused` 和 `replay` 是两组配置名。网格后面的 0 和 1 表示这 25 次结束后留下了几份本地图。接着的 10.986 和 8.2845 是第 6–25 次的中位数。方括号里才是按时间顺序记录的每次耗时。

两边前两次都在 11–13 ms 左右。第三次，一边用了 11.048 ms，另一边用了 47.748 ms。**47.748 ms 包含这次调用本身的计算。** 对照同序号的 11.048 ms，这次多花了 36.700 ms。把前两次也加上，到第三次结束一共多花 36.928 ms。

### 第 17 次才追平前面的开销

下图中每一个点都从第 1 次开始累加。纵轴用只开融合的累计时间减去加了执行图的累计时间。曲线在零线下方，表示跑到这里多花了时间。越过零线后，前面的额外开销才被后面的节省抵消。

![Ascend 950DT 上两种网格的逐次累计节省量。34×46 在第17次转正，48×48 到第25次仍为负。](plates/dyn-cost.png)

蓝线是 34 × 46。到第 16 次还多花 2.732 ms，第 17 次累计节省 0.304 ms，第 25 次节省 20.476 ms。这个交点来自本轮逐次记录，换一批负载、设备或软件版本都可能移动。

橙线是 48 × 48。只看第 6–25 次，中位数从 11.3125 ms 降到 11.0835 ms，确实快了一点。但第三次调用花了 33.521 ms。把 25 次加起来，仍然多花 **19.844 ms**。

### 横图先录，竖图沿用

**Ascend 950DT，每种网格连续 25 次，单位 ms**

| 网格 | 只融合 | 加执行图 | 节省 |
| --- | ---: | ---: | ---: |
| 34 × 46 | 275.785 | 255.309 | +20.476 |
| 46 × 34 | 275.393 | 210.662 | +64.731 |
| 48 × 48 | 284.484 | 304.328 | −19.844 |
| **合计** | **835.662** | **770.299** | **+65.363** |

中间一行省下的时间最多。日志里第一段结束时有 1 份图，第二段结束时仍是 1 份，第三段才变成 2 份。竖图直接沿用横图的记录，没有第二次录图的开销。

换个角度看，横图和方图两段加起来只净省了 0.632 ms。整组节省的 65.363 ms 里，有 64.731 ms 来自竖图这一段。竖图排在横图后面，已经用上了前面录好的图。要单独比较方向的影响，可以清空缓存换个顺序，让竖图先录。

**Ascend 910C，每种网格连续 25 次，单位 ms**

| 网格 | 只融合 | 加执行图 | 节省 |
| --- | ---: | ---: | ---: |
| 34 × 46 | 449.597 | 468.762 | −19.165 |
| 46 × 34 | 450.416 | 445.285 | +5.131 |
| 48 × 48 | 641.930 | 659.253 | −17.323 |
| **合计** | 1541.943 | 1573.300 | **−31.357** |

Ascend 910C 的竖图也用上了已有执行图，但这 25 次只节省 5.131 ms，抵不过另外两段的额外开销。若业务的形状和重复次数接近这轮实验，在 910C 上我会先只开融合。在 950DT 上，我会先查同一个进程里横竖图合计能复用多少次，再决定是否留槽位。

## 7. 在服务里检查执行图的使用情况

### 开关和单次输入上限

[SGLang · vision.py 第 691–703 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L691-L703)

![vision.py 红框标出第 693 至 697 行，读取容量并选择本地行数上限](plates/code-20-vision-691.png)

<details>
<summary>展开源码 · 读取容量并选择本地行数上限</summary>

```python
def vision_execution(attn):
    """Reuse grid inputs even when graph capture and block fusion are off."""
    arch35 = npu_utils.is_npu_arch35()
    graph_runner = DSV41VisionGraphCache(
        envs.SGLANG_NPU_VIT_GRAPH_CAPACITY.get(),
        max_patches=MAX_GRAPH_PATCHES_950 if arch35 else MAX_GRAPH_PATCHES_910C,
    )
    fused_blocks = None
    if (
        envs.SGLANG_NPU_VIT_FUSION.get()
        and (arch35 or npu_utils.is_npu_arch22())
        and _supports_fused_blocks(attn)
    ):
```

</details>

`SGLANG_NPU_VIT_GRAPH_CAPACITY` 控制每个进程里本地图和分片图合计的容量，[默认值为 0](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/environ.py#L1523-L1526)。第 700 行另读 `SGLANG_NPU_VIT_FUSION` 控制算子融合。要测回放的增量收益，可以让两组服务都启用融合，仅把容量从 0 改成 2。先确认安装的算子支持融合，并检查启动日志有没有[回退提示](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L698-L724)。

第 696 行为本地执行图选择图块行数上限。以 64 × 64 的网格为例，输入有 4,096 行。

- Ascend 950DT 的上限为 4,096。判断写的是[大于上限才跳过](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L315-L320)，刚好相等仍可参与预热。
- Ascend 910C 的上限为 3,072。这份输入若到达本地 `run`，会普通执行。增加槽位只会改变能留几份图，单份图的上限不变。

这里限定在单卡本地路径。多卡把一张图片切开后，还要核对通信组、分片长度和各卡的执行计划，详见[多卡录图与回放的同步](https://github.com/AkiYangDev/sglang/issues/55)。本地的第三次录图规则不能直接套过去。

### 多图测试还要检查分组

[SGLang · vision_tower.py 第 244–252 行](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L244-L252)

![vision_tower.py 红框标出第 246 至 251 行，打包条件随架构和图容量变化](plates/code-20-vision_tower-244.png)

<details>
<summary>展开源码 · 打包条件随架构和图容量变化</summary>

```python
def can_pack_images(self):
    fused = self.fused_blocks is not None
    if fused and npu_utils.is_npu_arch35():
        return True
    return (
        (self._use_rotary_mul or fused)
        and not self.graph_runner.capacity
        and self._can_inline_blocks()
    )
```

</details>

第 246 行允许 Ascend 950 系列在融合实现可用时打包。走到第 248–252 行的另一条分支，条件中有 `not self.graph_runner.capacity`。这意味着在 Ascend 910C 上，原来可以打包的两张图，开启图容量后可能改成分别处理。

因此，多图对照时要把[打包后的实际分组](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L570-L587)也记下来。若一组是 `(768, 960)`，另一组变成先 `(768,)` 后 `(960,)`，视觉编码器调用次数已经不同。此时测得的是整套配置的差异。要分清回放本身占多少，先用固定的单图做对照。

### 排查时先看每个工作进程的记录

同一条服务有多个工作进程时，建议在调试环境记录下面几项。它们是建议补充的观测字段，默认日志未必全部提供。

| 先看到的现象 | 接下来查的记录 |
| --- | --- |
| 客户端连续发了十次同图，始终看不到录图 | 有没有命中图像向量缓存。实际进入视觉编码器几次，分别落在哪个进程 |
| 形状看起来相同，却一直普通执行 | 对照每图长度、流、数据类型、当前容量和行数上限。再查[任务队列模式](https://github.com/sgl-project/sglang/blob/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L59-L65)，这一版在模式 2 下不会新录图 |
| 横竖交替后输出异常 | 对照完整网格和位置表，保留上一次输出，下一次回放后再读一遍 |
| 复用次数多，总时间却更长 | 把首次调用、录图当次和之后每一次都加进去，同时检查多图分组与设备内存峰值 |

若要给线上服务选容量，先按进程保留一段真实的到达顺序，剔除直接复用图像向量的请求。用这段序列比较容量 0、1、2 下的行为，再选少量配置做设备测试。保持相同的图片顺序、并发、请求速率、输出长度和缓存初始状态。除了视觉段累计时间，还要看用户收到首个 token 的延迟和最慢那部分请求。一个短时间内只出现三次的形状，第三位用户可能恰好承担全部录图开销。

## 8. 复算记录和本地实验

### 从逐次耗时还原两张表

[设备日志节选](shapes/vision.log)　·　[450 次计时明细](shapes/calls.csv)　·　[复算脚本](shapes/measure.py)

把 `measure.py` 和 `calls.csv` 放在同一个目录，运行下面的命令。只用 Python 标准库，无需模型或 NPU。

```bash
python3 measure.py
```

CSV 每行对应一次调用。`us` 是整数微秒，`call` 是本段内的调用序号，`graphs_after` 来自整段 25 次结束时的图数量，不能当作这一行的即时状态。明细包含两台设备、三种网格和三种配置，每种 25 次。`native` 是未开融合的参照组，正文只取 `fused` 与 `replay` 做差。

<details>
<summary>展开复算输出、测试版本和计时范围</summary>

```text
Time in ms. Saved = fused - replay.
950DT   grid    fused    replay    saved
       34x46  275.785  255.309  +20.476
       46x34  275.393  210.662  +64.731
       48x48  284.484  304.328  -19.844
       total  835.662  770.299  +65.363
910C   grid    fused    replay    saved
       34x46  449.597  468.762  -19.165
       46x34  450.416  445.285   +5.131
       48x48  641.930  659.253  -17.323
       total 1541.943 1573.300  -31.357
950DT 34x46, cumulative savings (ms)
n= 3  -36.928
n=16   -2.732
n=17   +0.304
n=25  +20.476
48x48, median of calls 6-25 (ms)
950DT fused  11.3125
950DT replay 11.0835
910C  fused  25.6450
910C  replay 25.2925
```

- 设备数据取自 [#62103 早期回归](https://github.com/sgl-project/sglang/pull/62103) 的 TP1 测试，单卡，CANN 9.3.0.P250。测试用的是[当时的图管理实现](https://github.com/sgl-project/sglang/blob/d939b780c9e0557b49da742b59918ab62114e74c/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L291-L338)。本次重新汇总已有数据，未在当前提交上重跑设备测速。
- 测试加载 1214 的 266 份视觉相关权重张量。输入为固定种子生成的 BF16 图块，每组重复使用同一份输入。计时前后都同步设备，计入视觉编码、对齐和图像段拼接。与原生输出逐元素比较放在计时之后，两台设备日志均以 `PASS` 结束。
- 每种模式先运行四次初始化，清空图管理器，再用八种各出现一次的网格检查是否过早占槽。上面 450 次的统计只包含随后三段重复输入。每段第 6–25 次用于中位数，第 1–25 次全部计入累计时间。
- 每台设备、每种配置只有一条这样的序列。相邻调用共享状态，不能把它们当成 25 次独立冷启动。这里也没有统计 JPEG 解码、服务排队、语言模型预填充和文本生成。

</details>

### 在 CPU 上重现形状和顺序的影响

下载 [admission.py](shapes/admission.py) 和[对应版本的图管理源码](https://raw.githubusercontent.com/sgl-project/sglang/8810f7dbf5d98113bfa089a0dcb817a895cf9dff/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py)，放在同一目录。使用 Python 3.10 或更新版本。

```bash
python3 admission.py dsv41_vit_graph.py
```

脚本先校验源码版本，再提取实际的 `DSV41VisionGraphCache` 类。保留它的查键、预热、容量判断、切表和输出复制逻辑，用带编号的对象代替张量和设备操作。它能验证走了哪条代码路径，无法验证 NPU 算子精度和性能。

```text
A A A B C  cap=2 limit=4096 EECRE
X X X Y X  cap=2 limit=4096 EECER
D3 A9      cap=1 limit=4096 EECEEEEEEEEE
A9 D3      cap=1 limit=4096 EECRRRRRREEE
D3 A9      cap=2 limit=4096 EECEECRRRRRR
64x64      cap=1 limit=3072 EEEE
64x64      cap=1 limit=4096 EECR
```

A、B、C 对应开头的甲、乙、丙，D 是 48 × 48 的方图。`D3 A9` 表示先来 3 张方图，再来 9 张横图。X 和 Y 是第 4 节的双图输入。`E` 是普通执行，`C` 是捕获并首次执行，`R` 是后续复用。`cap` 是容量，`limit` 是本地行数上限。

第一行的 `EECRE` 就是开头三张图片的答案。甲先普通执行两次，第三次录图。乙换了坐标，接着用这份图。丙虽然和甲一样占 206 个语言模型位置，来到视觉编码器时却多了 164 行，需要从头预热。
