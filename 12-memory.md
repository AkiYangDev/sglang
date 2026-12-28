# 多模态推理中的显存占用与容量规划

四张 Ascend 950DT 跑了一小时图文问答。运行到 45 分 19 秒，0 号卡用了 92,618 MiB。四分多钟后，八条在途请求里，有三条各带了三张高清截图，0 号卡还是 92,618 MiB。

这一小时共采样 **686 次**，每张卡各自的读数都没变。期间发出的 2,890 条请求全部完成，共生成 1,215,360 个 token。再看客户端的计时，约 5% 的请求等了 5.75 秒或更久。

同一批请求要从两个角度看。设备记录了服务已经占住多少显存，客户端记录了还有多少工作等着做。下面把它们按时间放在一起。

![四卡长测第 44 到 51 分钟的实测 HBM 与按请求长度估算的位置数](plates/hbm-samples.png)

上图每个蓝点来自一次 `npu-smi` 采样，显示整张卡占用的高速显存，通常简称 HBM。下图每个橙点来自同一时刻的客户端记录。把当时还没收完回答的八条请求找出来，给每条请求的输入加上目标输出长度，两者都按 token 计。一个文字 token 可以是一个字、词的一部分或标点，图片也会展开成一段位置。缓存按一组连续的位置分配，这一组叫一页。这里每页 128 个位置，先把每条请求的长度向上补到整页，再求和。

运行到 45 分 19 秒，这笔预算是 **9,600 个位置**。运行到 49 分 36 秒，预算到了 **16,384 个位置**。两个点的客户端并发相同，后者多了约 71%。橙线是四卡服务收到的工作量估算，包含等待中的请求和还没生成的部分。它不能当作 0 号卡用掉的缓存页数。

规划容量时，先把手头的读数按单位分开。

| 需要做的决定 | 应该查的记录 |
| --- | --- |
| 下一批大图会不会把某张卡撑满 | 每张卡的可用字节、视觉计算峰值、同时运行的其他任务 |
| 一条请求能否读完图片、写完回答 | 图片展开后的输入长度、输出预算、单条长度限制 |
| 一组请求能否同时向前推进 | 各组可用的缓存页、运行请求数、每轮处理的输入量 |
| 可以向业务承诺多大并发 | 对应流量下的失败数、排队和响应时间 |

下面先读[四卡长测](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8119710125)的启动日志，再用[八卡实验](https://github.com/AkiYangDev/sglang/issues/50)里四种图片算一遍。两组都用 DeepSeek-V4.1-Flash-1214 和 SGLang。四卡把部分数据放在主机内存，八卡把它们留在设备上。下文只在各自的配置内算账。

## 1. 四卡服务启动时的三次显存读数

四卡实验用 CANN 9.3.0.P250 B221，开启解码图，关闭投机解码。打开[启动日志的第 23–34 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/mem1.txt#L23-L34)，每个阶段都会出现四行。`TP0` 等标记是进程在并行组里的编号，通常称为 rank。日志按各进程完成的先后写入，连续两行可能来自不同卡。

先挑出 TP0 的三行。下方保留原日志的 `GB` 标签，后文的显存计算用二进制单位，1 GiB = 1,024 MiB。

```text
[2026-12-27 19:39:45 DP0 TP0 EP0 PID123] Load weight end. elapsed=45.34 s, type=DeepseekV4ForCausalLM, quant=fp8, avail mem=9.89 GB, mem usage=80.72 GB.
[2026-12-27 19:39:47 DP0 TP0 EP0 PID123] Memory pool end. avail mem=9.78 GB
[2026-12-27 19:43:16 DP0 TP0 EP0 PID123] Capture target decode NPU graph end. bs=[1, 2], elapsed=208.79 s, mem usage=2.40 GB, avail mem=7.36 GB.
```

**加载权重。** 第一行的 `mem usage=80.72` 是加载阶段报告的占用，`avail mem=9.89` 是这个阶段结束时还能用的量。做下一步预算从 9.89 起算。权重已在卡上，再扣一次就算重了。

**建立缓存池。** 模型生成下一个词时会用到前文留下的注意力数据，常见的两类数据叫 Key 和 Value，合称 KV。SGLang 先分配一批存放这些数据的内存，再把其中的空位分给请求。建池后可用量从 9.89 降到 9.78，两个时点相差约 0.11 GiB。这组[启动参数](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/graph-serve.sh#L18-L21)显式设了 `--max-total-tokens 8192`，换个池上限，差值也会变。仅凭差值还分不出每个池的大小。

**录制解码图。** 服务把重复执行的计算记录下来，后续可以回放。第三行的 `bs=[1, 2]` 是这次录制的两档批大小，`elapsed=208.79 s` 是用时，`mem usage=2.40 GB` 是该阶段报告的占用。到这一步，可用量只剩 **7.36 GiB**。建池到录图结束的两次读数相差 2.42 GiB，日志里还有其他分配和取整，按各自的采样时点记录即可。

| 进程 | 加载后可用 | 建池后可用 | 录图后可用 |
| --- | ---: | ---: | ---: |
| TP0 | 9.89 | 9.78 | **7.36** |
| TP1 | 10.17 | 10.06 | 7.64 |
| TP2 | 10.17 | 10.05 | 7.64 |
| TP3 | 10.17 | 10.05 | 7.64 |

如果下一步四个进程都要各申请一块同样大的临时空间，先看 TP0。其他卡多出来的 0.28 GiB 不能直接给它用。7.36 GiB 也只是录图结束那一刻的读数，服务还要预热、接收请求、运行视觉模型。

### 这次把一部分权重放到了主机

模型有一张按编号查数据的表，叫 Engram。四卡实验最初把编码放在主机，配套的缩放值留在卡上。实验补丁把两者放在同一行，查询时一起取回。每张卡的权重占用从 86.45 降到 80.72 GiB，少了 **5.73 GiB**。

代价可以从[主存池日志](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/mem1.txt#L3-L6)读出来。每个成员预留 52 GiB，四个合计 208 GiB，比此前的 184 GiB 多了 24 GiB。每次取回的一行也从 256 字节增加到 288 字节。给机器选内存时，还得给图片解码、请求队列和其他进程留空间。这里的 208 GiB 是主机侧预留量。

## 2. 一小时内的显存读数和在途请求

这是同一次四卡长测的[原始终端截图](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/host-steady.png)。八个客户端各自等上一个回答收完再发下一条，连续发一小时，最后等已发出的请求完成。

![四卡长测的终端输出，包含输出长度、延迟和四张卡的 HBM](plates/hbm-terminal.png)

从下往上读这张图。

- `output lengths` 一行里，1,239 条生成了 128 个 token，1,238 条生成了 512 个，413 条生成了 1,024 个。长回答要把前文保留得更久。
- `HBM max` 和 `HBM last` 分别是采样最大值和末值。只看这两行还缺最小值。我重新读取了[原始采样](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/mem1.samples)，用[长测起点](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/steady.json)截出 3,600 秒，逐卡核对了最小值。四张卡各自的最小值都等于最大值。
- `TTFT` 记录从发请求到首个输出的时间。中位数是 556.43 ms，P95 达到 **5,749.29 ms**。也就是说，约有 5% 的请求要等 5.75 秒或更久才看到开头。如果业务要求 P95 在 2 秒内，这组八路配置就没有达标，尽管请求全部完成。

把服务想成已经分配好的一大片数组。新请求在里面领到一段位置，结束时把位置还给空闲列表。数组还在，驱动看到的分配量就可以保持不变。另外，框架的内存分配器也可能把用完的临时块留给下次复用。单靠这条平线无法区分两者各占多少。

[客户端发出和收完请求的代码](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/load.py#L92-L103)给出了开头那张图的对齐方法。对每个采样时刻 `t`，保留 `start ≤ t < end` 的请求。比如其中一条三图请求，输入 2,553，目标输出 1,024，合计 3,577。每页 128 个位置，27 页只有 3,456 个位置，要按 28 页也就是 3,584 个位置做预算。

这个算法把每个请求都算到最长，方便比较不同流量。服务运行时按进度分配，也可能复用前缀、回收滑窗以外的数据。两次设备采样相隔约 5 秒，几十毫秒内申请又释放的临时空间也可能从未出现在采样里。

<details>
<summary>复查一小时内的 686 个采样点和 2,890 条请求</summary>

下载文末资料，在 `capacity` 目录执行 `python3 replay.py`。脚本只读 [请求起止时间和长度](capacity/requests.csv)、[采样值](capacity/hbm.csv) 和 [起始时间](capacity/steady.json)。数据来自[逐请求明细](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/steady.jsonl)，保留时间戳和长度，没有保留图片内容。这里列出极值第一次出现的时间，图中取第 44 至 51 分钟，期间还出现过同样的最大值。

```text
requests 2890 output 1215360
samples 686 in_flight [8]
NPU0 MiB  min 92618  max 92618
NPU1 MiB  min 92226  max 92226
NPU2 MiB  min 92238  max 92238
NPU3 MiB  min 92183  max 92183
min planned slots  9600  at 2718.908 s
max planned slots 16384  at 146.036 s
```

[查看复算脚本](capacity/replay.py) · [四个进程的启动日志摘录](capacity/startup.txt)

</details>

## 3. 八卡服务里的图片大小与输入长度

从这一节起换用八卡实验。下面先算一张图给语言模型增加多少行，再算这些行要保留多久。四卡日志里录图后剩下的 7.36 GiB 到这里就不再参与计算。

接下来换到八卡实验。这里使用 CANN 9.3.0.P036 B226，Engram 分片留在设备上，关闭执行图、投机解码、前缀复用和图片缓存。源码截图取自当时运行的 [SGLang 提交 98dcd6e](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a)，红框标出了参与计算的行。图下可以展开并复制源码。

### 从图片尺寸算到输入长度

先看[原图尺寸](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/README.md)和[缩放函数](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L94-L116)。图像预处理程序把图切成小块，每块叫一个 patch。视觉编码器先处理这些小块，再由后面的模块把相邻小块的特征合并，交给语言模型。

1. 猫图原宽 574、高 424。面积低于这版配置的 295,936 像素，等比例放大并取整到 632 × 467，再把两边向上补到 14 的整数倍，得到 644 × 476。
2. 每块 14 × 14 像素。高度方向有 476 ÷ 14 = 34 排，宽度方向有 644 ÷ 14 = 46 列。视觉编码器要处理 **1,564 块**。
3. 每个方向按 3 合并，边缘不足一组也保留。34 ÷ 3 向上取整为 12，46 ÷ 3 向上取整为 16，得到 **192 个内容位置**。

[SGLang · deepseek_v41_image_processing.py 第 49–57 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L49-L57)

![deepseek_v41_image_processing.py 红框标出第 49 至 50 行，合并后的网格加换行和边界](plates/code-13-deepseek_v41_image_processing-49.png)

<details>
<summary>展开源码 · 合并后的网格加换行和边界</summary>

```python
def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int):
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio
    )
```

</details>

红框里的 `n_llm_h` 和 `n_llm_w` 已经是合并后的排数和列数。每排末尾留一个换行位置，所以括号里是列数加一。整张图再加开头和结尾两个位置。猫图就是 `12 × (16 + 1) + 2 = 206`。

![横图12排竖图16排，各有192个内容位置，换行相差4个](plates/hbm-grid.png)

同一组测试中的狗图恰好是 424 × 574，合并后有 16 排 12 列，最终占 210 个位置。于是猫、狗、猫三张图合起来占 `206 + 210 + 206 = 622` 个位置。只拿单图结果乘三会少算四个。

### 从 206 行算到 2.01 MiB

每个位置送给语言模型的输入是一行数字，叫作向量。这里一行有 5,120 个数。按 BF16 存放，每个数占 2 字节，一行恰好是 10 KiB。

[SGLang · vision_inputs.py 第 24–35 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L24-L35)

![vision_inputs.py 红框标出第 33 至 35 行，按排插入换行并拼接首尾](plates/code-13-vision_inputs-24.png)

<details>
<summary>展开源码 · 按排插入换行并拼接首尾</summary>

```python
def pack_image_span(
    features: torch.Tensor,
    height: int,
    width: int,
    start: torch.Tensor,
    newline: torch.Tensor,
    end: torch.Tensor,
) -> torch.Tensor:
    """Build the complete cached span without device masks or dynamic indexing."""
    grid = features.reshape(height, width, start.numel())
    rows = torch.cat((grid, newline.expand(height, 1, -1)), dim=1)
    return torch.cat((start[None], rows.flatten(0, 1), end[None]))
```

</details>

第 33 行把 192 行内容排回 12 排。第 34 行的 `expand` 让每排都能读到同一个换行向量，`cat` 把内容和换行拼起来。第 35 行展开各排，再拼上开头与结尾。这一张图的完整结果是 `[206, 5120]`。

```text
206 行 × 5,120 个数 × 2 字节 = 2,109,440 字节
2,109,440 ÷ 1,048,576 ≈ 2.01 MiB
```

**2.01 MiB 是这一个结果张量的数据量。** 张量就是按形状排好的多维数组，`[206, 5120]` 表示 206 行、5,120 列。 在这条请求里，加上问题和对话模板，服务报告的输入总长是 228。若整条一次处理，输入向量按同一精度存放，大小约为 2.23 MiB。228 已经包含图片的 206 个位置。

[SGLang · vision_inputs.py 第 190–200 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L190-L200)

![vision_inputs.py 红框标出第 195 至 198 行，将图像向量写回输入的对应行](plates/code-13-vision_inputs-190.png)

<details>
<summary>展开源码 · 将图像向量写回输入的对应行</summary>

```python
if spans is None:
    return model_ids, model._prepare_mm_embeddings(input_ids, batch)

# Chunks without overlapping images stay on the token-only path.
embeds = None
if spans:
    embeds = model.get_input_embeddings()(model_ids)
    for start, rows in spans:
        embeds.narrow(0, start, rows.shape[0]).copy_(rows)
batch.mm_input_embeds = embeds
return model_ids, embeds
```

</details>

第 196 行先取得这一批输入的向量。`narrow` 在第 0 维沿行号选出图片要填的区域，`copy_` 把图片向量写入这片区域。这里能同时看到两件事。

- 算上下文时，图片写回已有位置，所以只算 228 个位置。
- 算内存峰值时，复制过程中来源和目标可以同时存在。只算目标会遗漏来源，把整个流程里出现过的所有张量都相加又会算进早已释放的空间。

更早的视觉计算还会产生中间结果。比如单看一个形状为 `[1564, 16, 64]` 的 BF16 张量，就有 3.05 MiB。可以在[真实设备时间线的解读](https://github.com/AkiYangDev/sglang/issues/63)中找到这次视觉注意力的形状。即便先后执行了 32 层，也不能直接乘 32 当成峰值，得看前一层的空间何时可以复用。

### 一张大图比三张小图多了 366 个输入位置

下面的[四组请求](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L16-L21)使用相同提问。每组有 20 条单路和 32 条八路正式请求，均生成 16 个 token。视觉块数按尺寸和缩放函数计算。图片行数取自同批图片的[独立单卡视觉测试](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/sg97.json)，完整输入取自[八卡整模的 208 条请求](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-bench.jsonl)。

| 图片组合 | 视觉块数 | 图片行数 | 完整输入 |
| --- | ---: | ---: | ---: |
| 猫 | 1,564 | 206 | 228 |
| 猫、狗、猫 | 4,692 | 622 | 646 |
| 2,400 × 1,700 大图 | 8,580 | 990 | 1,012 |
| 大图、狗、宽图 | 18,336 | 2,170 | 2,194 |

一张大图的视觉块数是猫狗猫三张图的 **1.83 倍**，完整输入也多了 366 个位置。给接口设“每条最多三张图”时，仍要单独测试一张大图。单图的文字和模板占 22 个位置，三图占 24 个位置。换提示词、聊天模板或模型后，优先读取新请求的 `usage.prompt_tokens`。

<details>
<summary>大图的 8,580 块超过源码中的 8,192，仍能单独执行</summary>

这里有两个数值碰巧都叫 8,192。一个是[视觉组包预算](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L68-L69)，单位是 patch，另一个是服务上下文，单位是语言模型的位置。即便两者数值相同，也没有换算关系。

[SGLang · vision.py 第 532–546 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L532-L546)

![vision.py 红框标出第 537 至 542 行，根据块数和布局决定下一组起点](plates/code-13-vision-532.png)

<details>
<summary>展开源码 · 根据块数和布局决定下一组起点</summary>

```python
def image_group_slices(grids: list[tuple[int, int]], patch_limit: int):
    """Group consecutive images with compatible FIA layouts within the budget."""
    # A zero budget keeps each image in its own group.
    start = rows = 0
    aligned = None
    for i, (h, w) in enumerate(grids):
        size = h * w
        current = _uses_aligned_fia(size)
        if i > start and (rows + size > patch_limit or current != aligned):
            yield slice(start, i)
            start, rows = i, 0
        rows += size
        aligned = current
    if start < len(grids):
        yield slice(start, len(grids))
```

</details>

大图的处理尺寸是 1,540 × 1,092，切成 110 列、78 排，乘起来就是 8,580。第 540 行先判断 `i > start`，即当前组里已经有图。只有继续加图时，才会因为合计大小越界或布局不同而结束上一组。单张大图可以自己占一组。[调用处](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L566-L576)还会检查设备、精度和模型能否组包。

因此，18,336 是三张混合图一共需要处理的块数。实际同时进入视觉计算的块数，还取决于分组。要量峰值，保留原图顺序，并记录每组的形状。

</details>

## 4. 从剩余显存到 KV 池的大小

图片向量送入语言模型后，各层还要保存供后续生成使用的注意力数据。这部分数据的大小由模型结构、存储精度和分片方式决定。前面算出的每行 10 KiB 只能用于输入向量。

### 静态显存比例

八卡[启动脚本](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/launch-sg.sh)设置了 `--mem-fraction-static 0.875`。下面两段代码分别计算运行时要留出的空间，以及还可以分给池子的部分。

[SGLang · kv_cache_configurator.py 第 3937–3946 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3937-L3946)

![kv_cache_configurator.py 红框标出第 3944 至 3944 行，按加载前的基数算运行时预留](plates/code-13-kv_cache_configurator-3937.png)

<details>
<summary>展开源码 · 按加载前的基数算运行时预留</summary>

```python
available_gpu_memory = get_available_gpu_memory(
    self.device,
    self.gpu_id,
    distributed=not solo_join and get_parallel().launch_world_size > 1,
    cpu_group=get_parallel().world_group.cpu_group,
)

slack_gb = pre_model_load_memory * (1 - get_schedule().mem_fraction_static)
if (
    self.device == "npu"
```

</details>

`pre_model_load_memory` 是加载前测得的内存基数。乘上 `1 − 0.875`，得到基础预留量。假设某个进程加载前测得 90 GiB，基础预留就是 11.25 GiB。

[SGLang · kv_cache_configurator.py 第 4007–4015 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/mem_cache/kv_cache_configurator.py#L4007-L4015)

![kv_cache_configurator.py 红框标出第 4007 至 4011 行，从当前可用量扣除两项预留](plates/code-13-kv_cache_configurator-4007.png)

<details>
<summary>展开源码 · 从当前可用量扣除两项预留</summary>

```python
mm_reservation_gb = mm_runtime_reservation_gb(
    is_multimodal=self.model_config.is_multimodal,
    mm_feature_transport=get_mm().mm_feature_transport,
)
rest_memory = available_gpu_memory - slack_gb - mm_reservation_gb
if self.mambaish_config is not None and not get_memory().enable_unified_memory:
    rest_memory = self._handle_max_mamba_cache(rest_memory)
    # The KV pool is backed after capture; keep the slack in its bound.
    rest_memory += mamba_slack_raise_gb
```

</details>

[预留前的准备工作](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3919-L3937)包括回收临时对象。这个 NPU 分支还会先准备常驻工作区，让它体现在可用量里。第 4011 行从**当前可用量**里减掉运行时预留，再减去后面还要分配的多模态预算。假设此时可用 20 GiB，多模态另留 1 GiB，暂时得到 `20 − 11.25 − 1 = 7.75 GiB`。这些是假设值，用来解释两个取数时点。其他分支还可能为特定模型和并行方式调整预算。

如果只把比例从 0.875 提到 0.90，按同一基数算，运行时就少留 2.25 GiB。KV 池原先装不下足够多的历史时，这个方向可能有用。首批大图已经在申请临时空间时失败，再挤掉这部分余量，风险会更高。

<details>
<summary>图像缓存打开后，哪些空间会提前从 KV 预算扣掉</summary>

[SGLang · kv_cache_configurator.py 第 346–360 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/mem_cache/kv_cache_configurator.py#L346-L360)

![kv_cache_configurator.py 红框标出第 351 至 353 行，计算多模态缓存的预留量](plates/code-13-kv_cache_configurator-346.png)

<details>
<summary>展开源码 · 计算多模态缓存的预留量</summary>

```python
"""Multimodal GPU memory allocated only after the KV pool is sized
(mm embedding cache + GPU feature-transport pools); reserve it out of
the KV budget so it doesn't have to fit in the runtime slack."""
if not is_multimodal:
    return 0.0
reserved_mb = 0 if is_pure_pd_decode() else envs.SGLANG_VLM_CACHE_SIZE_MB.get()
if mm_feature_transport in ("cuda_ipc", "cuda_vmm"):
    reserved_mb += envs.SGLANG_MM_FEATURE_CACHE_MB.get()
if reserved_mb > 0:
    logger.info(
        "Reserving %.2f GB of the KV budget for post-sizing multimodal "
        "allocations (feature-transport pools + embedding cache).",
        reserved_mb / 1024,
    )
return reserved_mb / 1024
```

</details>

第 351 行处理图像向量缓存，纯解码节点有单独分支。第 352–353 行只在列出的 CUDA 传输模式下追加特征传输池。八卡实验将这两个环境变量都设为 0。关闭复用后，当前请求仍然需要生成图片向量并完成复制。主机上的预处理缓存还要另查进程内存，不能全部从 HBM 中减掉。

</details>

### full、SWA、C4 和 C128 的计数单位

普通注意力模型如果每层都完整保存 K 和 V，可以用一个简化算例理解量级。假设一张卡上有 32 层，每层本地保存 8 个 KV 头，每个头宽 128，K、V 各一份，都是 BF16。一个位置需要 `32 × 8 × 128 × 2 × 2 = 131,072` 字节，也就是 128 KiB。连续 1,024 个位置就需要 128 MiB，另算分页和管理开销。若本地有 12 GiB 可分给这样一个池，按相同长度、没有共享计算，最多是 96 条。遇到单组最多运行 16 条的限制，就得按 16 条继续验算。

这次 DeepSeek 的实现还保留最近一段上下文的滑动窗口，并对部分历史做压缩。[八卡调度优化组](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/README.md)记录了以下数量。

| 字段 | 记录值 | 用途 |
| --- | ---: | --- |
| full | 8,133,888 | 以原始序列位置计的逻辑规模 |
| SWA | 16,512 | 滑动窗口使用的位置 |
| C4 | 2,033,472 | 对应这一组的四倍压缩历史 |
| C128 | 63,546 | 对应这一组的 128 倍压缩历史 |

[SGLang · pool_configurator.py 第 2259–2271 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/model_executor/pool_configurator.py#L2259-L2271)

![pool_configurator.py 红框标出第 2261 至 2263 行，扣除固定状态并按页取整](plates/code-13-pool_configurator-2259.png)

<details>
<summary>展开源码 · 扣除固定状态并按页取整</summary>

```python
    + c4_state_fixed_bytes
)
available_bytes_for_tokens = max(available_bytes - fixed_bytes, 0)
full_token = int(available_bytes_for_tokens / self.bytes_per_full_token)
full_token = full_token // page_size * page_size
# The coefficient excludes reserved pages. Remove the few full pages
# needed to cover them, including indexer rounding at this capacity.
while full_token > 0 and (
    full_token * self.bytes_per_full_token
    + self._get_low_ratio_kv_padding_bytes(full_token)
    > available_bytes_for_tokens
):
    full_token -= page_size
```

</details>

先从总预算扣掉[固定状态和窗口等开销](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/model_executor/pool_configurator.py#L2253-L2260)，再用剩余字节除以每个逻辑位置的成本。第 2263 行按整页向下取整。下面的循环还会检查额外填充能否放下，放不下就再减一页。

[SGLang · pool_configurator.py 第 2075–2081 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/model_executor/pool_configurator.py#L2075-L2081)

![pool_configurator.py 红框标出第 2076 至 2079 行，逻辑位置与压缩池的对应关系](plates/code-13-pool_configurator-2075.png)

<details>
<summary>展开源码 · 逻辑位置与压缩池的对应关系</summary>

```python
return _DSV4PoolSizes(
    full_max_total_num_tokens=full_token,
    swa_max_total_num_tokens=swa_tokens,
    c4_max_total_num_tokens=full_token // (4 * self.c4_shrink_factor),
    c128_max_total_num_tokens=full_token // 128,
    # Unified_kv: request-scoped, finalized once concurrency is known.
    # Otherwise the ring is addressed per SWA page (swa_loc // page_size).
```

</details>

第 2078 行的 C4 公式还带一个 `c4_shrink_factor`，这组数对应系数 1。手算一遍，`8,133,888 ÷ 4 = 2,033,472`，`8,133,888 ÷ 128 = 63,546`。同一段历史需要这些不同的存储形式，把三项相加会重复计算可接收的请求。滑窗还有自己的生命周期，直接拿 16,512 去除整条输入长度也会算错。

## 5. 单条长度、单轮输入和同时运行的请求数

八卡实验的注意力按数据并行分成 8 组，简称 DP8。每组处理分给自己的请求。其他层还会跨卡协作，不能把它理解成 8 套互不相干的模型。先看传给服务的参数。

```text
--attn-dp-size 8            --max-running-requests 128
--chunked-prefill-size 32768
--context-length 8192       --page-size 128
```

**每组。** 配置里写了 128 条，按八组分是每组 16 条。某一组先收到了 16 条请求，另一组仍有空位，能否继续接单还取决于后续请求发往哪一组。

**每轮。** 生成前先处理已知输入，这一步叫预填充，常用英文名 Prefill。输入太长时可以拆成几轮。这组的分块预算是 `32,768 ÷ 8 = 4,096`。这笔预算按输入位置计算。

[SGLang · parallel_hook.py 第 505–515 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/arg_groups/parallel_hook.py#L505-L515)

![parallel_hook.py 红框标出第 506 至 511 行，按注意力数据并行组数分摊分块预算](plates/code-13-parallel_hook-505.png)

<details>
<summary>展开源码 · 按注意力数据并行组数分摊分块预算</summary>

```python
assert cfg.tp_size % cfg.attn_dp_size == 0
original_chunked_prefill_size = cfg.chunked_prefill_size
declare_resolution(
    server_args,
    "_handle_data_parallelism",
    chunked_prefill_size=cfg.chunked_prefill_size // cfg.attn_dp_size,
)
logger.warning(
    f"DP attention is enabled. chunked prefill size is adjusted "
    f"from {original_chunked_prefill_size} to {cfg.chunked_prefill_size}."
)
```

</details>

红框里的 `//` 表示整数除法，右边是注意力的 DP 组数。日志若已写明从 32,768 调整到 4,096，后续计算直接用 4,096，再除一次就只剩 512 了。

![每组预填充按4096个输入位置计算，三种图片组合能完整放入的请求数](plates/hbm-chunks.png)

假设这一轮从空闲开始，没有已命中的前缀，也没有先前没读完的请求。只算长度，猫图能排 17 条，但每组最多运行 16 条。大图放四条还剩 48 个位置。混合三图放一条后还剩 1,902 个位置，第二条的 2,194 个位置放不全。

如果队列里接着来的是单张猫图，1,902 个位置按长度还能装下 8 条。若来的是另一条混合三图，调度器可以在允许分块时先处理其中一部分。实际排法还受页对齐、已用资源和调度策略影响。**每轮能完整读入几条，与服务能同时保留几条正在生成的请求，是两个不同的数。**

<details>
<summary>请求上限、预填充分块和滑动窗口之间的关系</summary>

[SGLang · pool_configurator.py 第 1679–1685 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/model_executor/pool_configurator.py#L1679-L1685)

![pool_configurator.py 红框标出第 1680 至 1684 行，计算每个工作进程的请求上限](plates/code-13-pool_configurator-1679.png)

<details>
<summary>展开源码 · 计算每个工作进程的请求上限</summary>

```python
self.attn_dp_size = kvc.attn_dp_size
self.requested_max_running_requests_per_worker = (
    max(1, get_schedule().max_running_requests // kvc.attn_dp_size)
    if get_schedule().max_running_requests is not None
    else None
)
self.disaggregation_mode = get_disagg().disaggregation_mode
```

</details>

第 1681 行把显式指定的运行请求数按注意力 DP 组数分配。这里得到的是配置要求，服务最终接受的数还要查启动结果。

[SGLang · pool_configurator.py 第 1484–1501 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/model_executor/pool_configurator.py#L1484-L1501)

![pool_configurator.py 红框标出第 1496 至 1500 行，滑动窗口还要给处理中分块留位置](plates/code-13-pool_configurator-1484.png)

<details>
<summary>展开源码 · 滑动窗口还要给处理中分块留位置</summary>

```python
trailing_tokens = window + retention + page_size
per_request = trailing_tokens + get_max_decode_ahead(page_size) + headroom

if max_running_requests is None:
    max_running_requests = get_schedule().max_running_requests
num_reqs = max(1, max_running_requests // attn_dp_size)
if decode_node:
    return (
        per_request * num_reqs
        + (window + page_size) * get_disagg().disaggregation_decode_extra_slots
    )
else:
    chunks_in_flight = 1 if get_schedule().disable_overlap_schedule else 2
    return (
        per_request * num_reqs
        + chunks_in_flight * get_schedule().chunked_prefill_size
        + page_size
    )
```

</details>

红框是非独立解码节点的计算分支。第一项给每条运行请求保留窗口和回收前仍占用的位置。第二项给尚在处理的预填充分块留空间，取决于是否关闭重叠调度。末尾再加一页。采用[按请求数设上界的窗口池](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/model_executor/pool_configurator.py#L1904-L1927)时，还要考虑前缀保留和页对齐。因此加大分块或提高运行请求上限，可能在发请求之前就改变窗口池预算。启用别的窗口布局时应看对应分支。

</details>

### 单条请求的输出预算

八卡实验实测只生成了 16 个 token。假设业务把输出上限改成 1,024，仍要求每条都能写满。混合三图的完整输入为 2,194，计算如下。

```text
总长            2,194 + 1,024 = 3,218
页数            25 页只能放 3,200，还差 18 个位置，需要 26 页
按页算的位置数   26 × 128 = 3,328
最后一页的余量   3,328 − 3,218 = 110
```

对四组输入都这样算一遍。表中后两列是规划值，假定没有前缀共享，按最长输出逐条取整。

| 请求 | 完整输入 | 输出 16 时的位置预算 | 输出 1,024 时的位置预算 |
| --- | ---: | ---: | ---: |
| 猫 | 228 | 256 | 1,280 |
| 猫、狗、猫 | 646 | 768 | 1,792 |
| 大图 | 1,012 | 1,152 | 2,048 |
| 混合三图 | 2,194 | 2,304 | 3,328 |

### 同一组里的 12 张猫图和 4 条三图请求

假设 12 条请求各带一张猫图，另 4 条各带三张混合图片，每条计划最多生成 1,024 个 token。先假设全部从头读入、没有共享前缀。下面三行用的是同一批请求。

| 先检查哪项限制 | 这批请求的计算结果 |
| --- | --- |
| 单条能否放进上下文 | 最长一条 `2,194 + 1,024 = 3,218`，小于 8,192 |
| 一轮能否读完 | 输入共 `12 × 228 + 4 × 2,194 = 11,512`。每轮最多 4,096，至少三轮 |
| 把每条都算到最长要留几页 | 猫图每条 10 页，三图每条 26 页，共 `12 × 10 + 4 × 26 = 224` 页，合 28,672 个位置 |

页数一行要逐条取整。假设先把总长加起来，再除以 128，`11,512 + 16 × 1,024 = 27,896`，向上取整只得到 218 页。这个算法让下一条请求接着用上一条末页的空位。在本文独立分页的预算里，它少算了 **6 页，也就是 768 个位置**。

这里的 16 条刚好用满一组的运行名额。即使再来一条很短的请求，也得看别的组还有没有空位。28,672 是按完整序列折算的规划值，滑动窗口只留近期内容，不能拿它直接去扣 SWA 的 16,512。

**这组八卡实验实际测到的整机最高并发是 8。** 上面的 16 条用来练习计算。要把某个并发数写到业务规格里，还要看实际负载下的峰值、排队时间和失败数。

<details>
<summary>在自己的机器上复算，或换成业务请求的输入长度</summary>

把 [plan.py](capacity/plan.py) 和 [cases.csv](capacity/cases.csv) 放在同一目录。Python 3.10 及以上即可，无需安装推理框架。第一条复算短答，第二条给每种请求预留 1,024 个输出，并分别算 16 条同类请求的总量。第三条只需脚本，把 `--prompt` 换成服务返回的完整输入长度。

```bash
python3 plan.py
python3 plan.py --output 1024 --copies 16
python3 plan.py --prompt 2194 --output 1024 --page 128 --chunk 4096 --context 8192
```

第二条的输出如下。

```text
case     input   total   pages   slots   all_slots   whole_inputs
single     228    1252      10    1280       20480             17
triple     646    1670      14    1792       28672              6
large     1012    2036      16    2048       32768              4
mixed     2194    3218      26    3328       53248              1
```

`pages` 和 `slots` 按一条请求计，`all_slots` 按指定份数合计。`whole_inputs` 只做分块预算除以输入长度的整数除法，因此第一行会显示 17。传给 `--chunk` 的是调整后的每组数值。如果单条总长超出 `--context`，脚本会输出 `exceeds context`。它没有模拟服务端的调度、滑窗和额外保留量。

</details>

### 接近上下文上限的请求

当输入长达 7,200，仍要求输出 1,024 时，合计 8,224，超过 8,192。即使当时整台机器只有这一个请求，也无法在这个上下文配置中保留全部输入并写满回答。此时可以缩短历史、减少图像位置、调低输出上限，或者单独验证更长上下文的配置。

[SGLang · utils.py 第 495–504 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/utils.py#L495-L504)

![utils.py 红框标出第 502 至 504 行，单条输入的额外保留量](plates/code-13-utils-495.png)

<details>
<summary>展开源码 · 单条输入的额外保留量</summary>

```python
max_req_len = min(context_len, kv_capacity)
if single_token_read:
    aligned_capacity = kv_capacity // kv_page_overhead * kv_page_overhead
    kv_input_limit = aligned_capacity - kv_page_overhead - 1
    max_req_input_len = (
        min(context_len - 1, kv_input_limit) - dllm_block_size - num_reserved_tokens
    )
else:
    max_req_input_len = max_req_len - 1 - 5 - dllm_block_size - num_reserved_tokens
return max_req_len, max_req_input_len
```

</details>

第 495 行从上下文和 KV 容量中取较小值。红框里的普通生成分支计算最长输入时还会留出首个输出位置、5 个位置的余量和其他保留项。接近边界时，应同时检查[运行进程确定的单条限制](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/tp_worker.py#L623-L632)和业务所需输出。版本不同，保留项也可能调整。

## 6. 用峰值、失败数和响应时间验收并发

先把目标写成一组可以复测的条件。举例来说，允许一到三张图，最长输出 1,024，首个输出 P95 不超过 2 秒。这个目标是假设的业务要求。下面的步骤可以用来找到符合自己要求的那一档并发。

### 启动与预热

在服务所在的机器保留完整启动日志。假设服务输出已经写到 `server.log`，另开终端筛选下面这些行。

```bash
grep -nE 'Load weight end|Memory pool end|Capture .*graph end|DSV4 memory calculation|DSV4 SWA sizing|max_total_num_tokens|max_running_requests|chunked prefill size' server.log
npu-smi info
```

逐个进程记下加载、建池、录图后的可用量，以及最终的池规模、请求上限和分块大小。核对进程编号和物理卡的映射，避免把 DP 组号当成卡号。启动完成后先跑一条普通请求，再跑第一次大图和第二次同尺寸大图，分别记录。第一次才建立的工作区会影响后续读数。

### 量出大图实际需要的临时空间

设备读数适合长期观察。需要查某一轮的瞬时峰值时，可以在隔离复测中，给**实际执行推理的进程**加一段测量。只在另一个终端启动 Python，读不到服务进程的分配器统计。

<details>
<summary>在 Ascend 推理进程里分别记录张量峰值和分配器峰值</summary>

下例是插入现有调用点的测量示例，`run_once` 由调用者传入。先预热，再把执行视觉编码或整次前向的无参函数传入，记录测的是哪一段。多卡场景需要各进程按原来的顺序执行相同的集体通信。

```python
import torch
import torch_npu

def measure_once(run_once):
    npu = torch.npu
    npu.synchronize()
    before = npu.memory_allocated()
    npu.reset_peak_memory_stats()
    result = run_once()
    npu.synchronize()
    peak = npu.max_memory_allocated()
    mib = 1024 ** 2
    print("device", npu.current_device(),
          "before_MiB", before / mib,
          "peak_MiB", peak / mib,
          "rise_MiB", (peak - before) / mib,
          "reserved_peak_MiB", npu.max_memory_reserved() / mib)
    return result
```

`peak_MiB` 是该进程分配器记录的张量占用峰值，`rise_MiB` 是它相对调用前的增量。`reserved_peak_MiB` 包含分配器留待复用的块，和张量占用有重叠。不要把两个峰值相加。驱动、通信库直接申请的空间以及其他进程的占用可能在统计之外。参见 [torch_npu 的内存统计实现](https://github.com/Ascend/pytorch/blob/7c57064e7547b4d67a9e0686da02d7f410b7b135/torch_npu/npu/memory.py)。

这段代码会同步设备并重置进程峰值，适合独立测量。正式测延迟与吞吐时移除它，恢复原有并行执行方式。本文的四卡记录来自设备采样，没有用这段代码补推毫秒级峰值。

</details>

### 逐档增加请求

| 复测顺序 | 保持不变 | 重点记录 |
| --- | --- | --- |
| 单张小图、三张小图、单张大图、混合三图 | 单路，短输出，相同提示词 | 输入长度、每组 patch 数、最吃紧卡的峰值 |
| 输出依次改成 128、512、1,024 | 同一组图、同一并发 | 实际生成长度、可用缓存页、请求完成后的回收 |
| 并发按 1、2、4、8 逐档上调 | 图文比例、输出分布、缓存策略 | 各组运行数和等待数、失败数、首个输出 P95 |
| 按业务到达速率重放，加入突发三图 | 使用上一轮达标的配置 | 队列能否回落、最慢一组的余量、整条响应时间 |

同一张图反复发送会高估缓存复用。分别做一次图片各不相同的测试和一次保留真实重复率的测试。记录前缀命中和图片缓存命中，区分两者。八个客户端等回答后才发下一条，服务变慢时自然会少发。按固定到达速率重放，才能看到持续有新请求进入时队列能否消化。

### 按失败发生的阶段调整

| 最先出现的现象 | 优先做的一次对照 |
| --- | --- |
| 权重还没加载完就显存不足 | 查同卡其他进程、各分片大小和加载临时副本。此时尚未建池，先查权重放置 |
| 建池时报可用空间不足 | 对照当前可用量和各项预留，核对显式池上限与静态比例，查窗口和固定状态开销 |
| 录图时失败 | 减少录制的批大小档位，或单独关图复测，记录建池后的可用量 |
| 单张大图就失败 | 保持单路，降低处理后的图像网格，分别测视觉编码与语言模型预填充。语言分块变小也可能仍要完整编码一张图 |
| 单路正常，多路同时来图才失败 | 先减少同时处理的图片或分块预算。另查是否在预填充和解码重叠时达到峰值 |
| HBM 平稳，等待数持续增加 | 分组查空闲页和运行数。页充足时继续查视觉计算、路由偏斜和队列，避免直接扩大 KV 池 |

回到开头的四卡服务，可以写进容量报告的是 **8 路闭环、一小时、2,890 条完成、0 失败、首个输出 P95 为 5.75 秒**。如果目标是 2 秒，下一轮值得先试的是同样图片和输出分布的 4 路，同时记录每组的排队时间和缓存余量。这样才能判断少一些并发能否换回合格的首个输出延迟。

[多模态缓存机制](https://github.com/AkiYangDev/sglang/issues/58) · [调度与首个输出延迟](https://github.com/AkiYangDev/sglang/issues/59) · [MindStudio 时间线](https://github.com/AkiYangDev/sglang/issues/60)
