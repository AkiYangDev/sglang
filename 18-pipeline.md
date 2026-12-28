# 多模态推理中的 CPU 与 NPU 流水并行

给模型发一张猫的照片，让它用英文描述画面。在 MindStudio 里放大这张图经过视觉编码器第 16 层时的记录。

视觉编码器里，**输出投影要读注意力的结果**。可在 CPU 上，投影函数已经返回了，NPU 还在算注意力。又过了 35.527 微秒，NPU 才开始算投影。

如果只看投影这一项，35.527 微秒很像一段可以省掉的等待。把它前面的算子也放进来，值得查的空档出现在了另一边。

![第 16 次视觉注意力附近的两条实测时间线。注意力前有 75.192 微秒的间隔，CPU 提交投影的 18.640 微秒则落在 NPU 的注意力计算内。](plates/pipe-pair.png)

上面一行记录服务器的处理器（CPU）何时调用函数，下面一行记录负责张量计算的加速卡（NPU）何时执行任务。两行共用一把时间尺，**0 是 NPU 开始算这次注意力的时刻**。负数表示发生在它之前。1,000 微秒（µs）等于 1 毫秒（ms）。

- **先看右边的两块橙色。** CPU 在 5.564 µs 进入投影函数，24.204 µs 返回。这一整段，下面的蓝条都还没走完。NPU 在 59.709 µs 算完注意力，59.731 µs 就开始投影。
- **再看左边的空白。** NPU 做完上一个算子，到开始注意力，中间隔了 75.192 µs。上面那条蓝色的 CPU 调用占了其中 62.350 µs。

两块蓝色表示同一次注意力在主机和设备上的活动。这一次它们前后错开了。真正重叠的是**上面的橙色和下面的蓝色**，也就是 CPU 在交代下一步，NPU 在做当前这一步。

下文先沿着这两行代码看一次投影，再回到图片上传和结果返回。单图部分用实测时间，多图部分按源码画出依赖顺序。这里的流水指主机准备、任务下发和设备计算在时间上交叠，与把模型的不同层放到不同卡上的流水线并行（PP）分开讨论。

## 1. 投影依赖注意力，CPU 可以提前提交

这张 JPEG 宽 574、高 424。缩放和补边后，模型把它切成 34 行、46 列小块，共 1,564 块。视觉编码器会反复更新每一块的表示。比如某一块落在猫耳朵上，模型可以把周围毛发、轮廓等区域的信息也用进来。

**注意力**负责把不同位置的信息汇集起来。它分成多个“头”并行计算，每个头给每块图像算出一组数。**输出投影**把多个头给出的数放在一起，再做一次带权重的组合。这里的投影位于视觉编码器内部，后面还有很多层要算。

### 源码里相邻的两行

这次[启用了融合视觉模块](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L374-L382)，把部分相邻操作合在一起执行。进入[逐层循环](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L398-L411)后，每层都会调到这里。读红框时，把 `context` 理解成“注意力的输出”。

[SGLang · vision_blocks.py 第 300–305 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L300-L305)

![vision_blocks.py 红框标出第 303 至 304 行，注意力输出作为投影输入](plates/code-19-vision_blocks-300.png)

<details>
<summary>展开源码 · 注意力输出作为投影输入</summary>

```python
def _attention(attn, x, project, query_ends, ends, context_grid, projection_sizes=None):
    q, k, v = project(attn, x)
    if context_grid is None:
        context = _attend(attn, q, k, v, query_ends, ends)
        return _project(attn.proj, context, projection_sizes)
```

</details>

第 301 行的 `project(attn, x)` 在准备注意力的三份输入。简单理解，Q 和 K 用来算各个位置之间的相关程度，V 是要按权重汇集的内容。[单卡分支](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L166-L170)还会把它们拆开，给 Q 和 K 加上位置相关的旋转。这就是图左下角的“旋转”。这里转的是向量，照片的朝向没有变。

本例沿 `context_grid is None` 往下读。第 303 行得到 `context`，第 304 行立刻把它交给 `_project`。继续走进这两个函数，可以把代码和采集里的名字对上。

[SGLang · vision_tower.py 第 104–111 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L104-L111)

![vision_tower.py 红框标出第 110 至 111 行，注意力输出合并头维度](plates/code-19-vision_tower-104.png)

<details>
<summary>展开源码 · 注意力输出合并头维度</summary>

```python
if out is not None:
    from sgl_kernel_npu.operators.attention import fused_infer_attention_score_out

    fused_infer_attention_score_out(q, k, v, out=out, **options)
    return

context, _ = vision_attention.fused_infer_attention_score(q, k, v, **options)
return context.flatten(1)
```

</details>

第 110 行调用融合注意力，在设备任务表里叫 `FusedInferAttentionScore`，下文简称 FIA。第 111 行的 `flatten(1)` 保留第 0 维，把后面的维度合起来。

| 这一步看到的张量 | 形状 | 一行里有什么 |
| --- | --- | --- |
| 注意力输出 | `[1564, 16, 64]` | 每块图像有 16 个头，每头 64 个数 |
| 合并头维度后 | `[1564, 1024]` | 16 × 64 个数排成一行 |
| 乘完权重、加完偏置 | `[1564, 1024]` | 仍然有 1,024 个数，值已经变了 |

这次 `aten::flatten` 里面能看到 `aten::view`。已有的内存布局允许换个形状看同一份数据。CPU 知道有多少行、每行多宽，就能准备下一步，整个过程不必把这 1,564 行数值读回主机。

[SGLang · vision_blocks.py 第 125–130 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L125-L130)

![vision_blocks.py 红框标出第 130 至 130 行，普通本地投影调用线性层](plates/code-19-vision_blocks-125.png)

<details>
<summary>展开源码 · 普通本地投影调用线性层</summary>

```python
def _project(layer, x, sizes=None):
    if not _is_replicated_linear(layer):
        return layer(x)[0]
    if sizes is not None:
        return _packed_linear(layer, x, sizes)
    return F.linear(x, layer.weight, layer.bias)
```

</details>

第 125–129 行保留了自定义投影和按多张图处理的入口。这次单图走到第 130 行。`F.linear` 在 CPU 轨道上显示为 `aten::linear`，里面有 `aten::addmm`。设备端对应矩阵乘任务，输入正好有 `[1564, 1024]`、`[1024, 1024]` 和长度 1,024 的偏置。

### 提交顺序和读取顺序

CPU 拿到一个设备张量，就知道结果将放在哪里、形状是什么。只要后续操作也交给设备，CPU 可以把“从这个位置读”写进下一条任务。**真正读取那块内存的是稍后执行投影的 NPU。**

设备上的一条**流**（stream）规定了排在其中的操作顺序。这里两个任务都在流 57 上，投影排在注意力后面，等轮到它读取时，注意力的结果已经写好。换成两条流，就要另外建立先写后读的顺序，第 5 节会用图片上传的代码来看。

## 2. 在 MindStudio 里对齐三条轨道

这是 [SGLang 与 vLLM Ascend 多模态架构对比](https://github.com/AkiYangDev/sglang/issues/63) 中 SGLang 调整组的同一份采集。八条请求并发发送，各带同一张猫图。这里只看第 0 个工作进程（rank 0）里的一次前向计算。

[查看 MindStudio Insight 原图](plates/arch-sg-insight.png) · [下载本次采集的数据库和时间线](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)

![MindStudio Insight 原图。紫色 EXTEND 条显示 bs=1、toks=228，下方选中的是第 16 次注意力的 CPU 调用，Wall Duration 为 62 微秒 350 纳秒。](plates/arch-sg-insight.png)

先读上方紫色长条 `step[EXTEND bs=1 toks=228]`。这一批有一条请求，在处理 228 个输入位置。1,564 个小块经过视觉编码和下采样后，变成 12 × 16 个内容位置，加 12 个换行和首尾两个边界，图片占 206 个位置。其余 22 个来自文字和模板。八条并发请求分到不同工作进程，所以这里看到 `bs=1`。

再读下方 `Slice Detail`。选中的 `npu::npu_fused_infer_attention_score` 在 **PyTorch 的 CPU 轨道**。`Wall Duration` 显示 `62us350ns`，也就是从进入到返回经过了 62.350 µs，里面还包含子调用。`Self Time` 扣除了嵌套调用，两者都不能当作 NPU 计算时间。

### 投影经过的两个 CPU 线程

把第一张图中零点以后的部分放大。下图按原始数据库里的时间戳重画，只保留与投影有关的事件和前面的注意力。空白处可能还有别的调用。

![投影的外层调用、内部入队、另一线程取出下发，以及设备流上的实际执行。前两行属于同一个 CPU 线程。](plates/pipe-queue.png)

1. **调用线程准备任务。** 5.564 µs 进入 `aten::linear`。其中 18.934–22.634 µs 的 `Enqueue@aclnnAddmm` 把任务放进主机侧队列。第二行是第一行的一部分，统计时不能再加一次。
2. **另一个 CPU 线程取出任务并下发。** `Dequeue@aclnnAddmm` 发生在 26.324–33.144 µs。此时上一线程的 `aten::linear` 已经返回。这里记录的是取出和处理这项任务的时间，任务在队列里等了多久要另算。
3. **NPU 执行投影。** 设备上的任务 471 从 59.731 µs 持续到 74.561 µs，实际执行了 14.830 µs。前一项注意力是任务 470。

现在可以把开头那 35.527 µs 拆开了。

| 从投影的 CPU 调用返回开始算 | 时间 |
| --- | ---: |
| 此时注意力还要算多久 | 59.709 − 24.204 = **35.505 µs** |
| 注意力结束到投影开始 | 59.731 − 59.709 = **0.022 µs** |
| 合计 | **35.527 µs** |

其中几乎全部时间都有前一项计算在进行。22 纳秒是两条记录的时间戳之差，读到两项任务紧挨着就够了。拿它估计一次硬件启动的固定成本，精度远远不够。

## 3. 32 次注意力前后的空档

沿着流 57，把每次 FIA 和前后的任务连成一组。前一项都是 `_split_rotary_kernel`，后一项都是输出投影。32 组来自同一张图的 32 个视觉层。

**投影这一侧**，32 次 CPU 调用都和前面的 NPU 注意力有重叠。其中 31 次完整落在注意力计算期间。只有第 1 次提前了 1.407 µs 开始，结束时注意力还在算。32 次投影的 CPU 调用加起来有 650.460 µs，其中 649.053 µs 与注意力重叠。

如果把投影的主机调用优化掉一半，而设备上的前一项注意力仍在算，投影很可能照旧在原来的时刻开始。CPU 会更早腾出手，能否让整条请求提早完成，还要看后续任务。

**注意力之前**的情况不同。下图把每一层前一个旋转算子的结束时刻对齐到零，柱顶是该层 FIA 的设备开始时间。第 16 根柱子对应开头那段 75.192 µs。

![32 层注意力前的间隔，柱高为前一个旋转算子结束到 FIA 开始，蓝色和橙色合起来是期间的主机调用，橙色是其中的工作区查询。](plates/pipe-gaps.png)

每根柱子从下往上读。灰色底柱画出设备任务间隔，蓝色覆盖主机侧注意力调用，橙色再标出调用内部的一段。**橙色已经算在蓝色里，蓝色又包含在整根柱子的高度里。**

回到第 16 次。NPU 做完旋转，过了 3.806 µs，CPU 才进入注意力函数。函数内部有一次 `aclnnInnerFusedInferAttentionScoreGetWorkspaceSize`，占 14.080 µs。工作区是计算时临时存放中间数据的空间。这里查的是执行需要的工作区大小，单看这个名字还无法断定发生了多大的内存分配。

| 检查范围 | 在这份数据里读到的数值 |
| --- | ---: |
| 32 个间隔的最小值、中位数、最大值 | 45.403、52.001、120.578 µs |
| 这 32 个间隔合计 | 1,859.044 µs |
| 其中与主机侧注意力调用相交 | 1,535.579 µs |
| 其中与工作区查询相交 | 452.130 µs |

脚本还查了同一份数据库里**所有流**的 `TASK` 表。32 个间隔内都没有其他已记录的任务覆盖。这能排除“同一份记录里另一条流正好在做别的任务”这一解释。其他卡在做什么、主机线程期间有没有被操作系统切走，仍需各自的记录。

### 下一次实验先量注意力的提交

如果只安排一轮实验，我会先保留这套单图输入和设备算子，在图片网格尺寸反复相同时，检查准备注意力参数、查询工作区和入队这几步。第 16 层里，直到旋转结束后 58.846 µs，CPU 才开始给 FIA 入队。即使把后面的投影提交再提前，前面这段空档依然存在。

可以按以下顺序验证。

1. 同一批图片先预热，多轮重复采集。逐层记下旋转结束、FIA 入队、FIA 设备开始三个时刻。第一层单独列出，避免只根据最高的那根柱子选优化方向。
2. 先试一个变量，例如复用同一网格下不变的长度信息。对照[传入注意力的参数](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L93-L103)，换图、换分组时重新核对边界。输入张量的地址、工作区和执行器各有自己的使用期限，形状相同不足以证明它们可以共用。
3. 同时查注意力前的间隔和整段视觉编码耗时。如果 CPU 先入队了，设备开始时间却没动，继续查下发线程和流依赖。若设备也提早了，再关闭采集，固定请求数、并发、图片、输出长度和缓存设置，比较首个 token 延迟（TTFT）的中位数和 P95，并复核输出。

这里的 1.859 ms 是一张图上观察到的间隔总和。实际能省多少，需要上述对照实验。

## 4. 从 JPEG 到设备输入

前面的时间线开始时，照片早已拆成小块。往请求入口看，CPU 还要读图片、解码、决定目标尺寸。这个阶段也可以提前做，前提是手里还有别的图片可准备。

先用三张互相独立的图片算一遍。假设图片都已到达，每张在 CPU 上准备 4 ms，在 NPU 上处理 7 ms。把搬运算在准备阶段里，假设两边有独立资源，最多允许一张准备好的图在等。

![三张图片的教学算例。串行需要 33 毫秒，提前准备下一张后需要 25 毫秒，第一张都在第 11 毫秒完成。](plates/pipe-buffers.png)

逐张等结果，三张用时 3 × (4 + 7) = 33 ms。下半图里，CPU 在第 4–8 ms 准备乙，乙到第 11 ms 才能上卡。这时位置腾出来，CPU 开始准备丙。三张在第 11、18、25 ms 完成。

**第一张仍然要 11 ms。** 变化在于第二张、第三张不用从上一张完成时才开始准备。若三张图属于同一条提问，模型需要全部图像结果，最后一张的完成时刻就很重要。若它们来自三个独立请求，第一位用户未必能更早看到回答。

这个算例只说明提前准备的效果。SGLang 里一张图由谁缩放、何时上传，要看实际交接的数据。

### CPU 把像素和缩放计划一起交出去

[SGLang · vision_preprocess.py 第 161–183 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L161-L183)

![vision_preprocess.py 红框标出第 175 至 179 行，返回像素张量、缩放计划和网格信息](plates/code-19-vision_preprocess-161.png)

<details>
<summary>展开源码 · 返回像素张量、缩放计划和网格信息</summary>

```python
def prepare_image_npu(image, config):
    """Send unnormalized HWC bytes only when the resize has bounded support."""
    if isinstance(image, np.ndarray):
        height, width, _ = image.shape
    else:
        width, height = image.size
    plan, lh, lw = _plan_image_resize(width, height, config)
    if (
        width > _MAX_DOWNSCALE * plan["resize_w"]
        or height > _MAX_DOWNSCALE * plan["resize_h"]
    ):
        return None
    if not isinstance(image, np.ndarray):
        image = np.array(image if image.mode == "RGB" else to_rgb(image))
    p = plan["patch_size"]
    return (
        torch.from_numpy(image),
        plan,
        plan["height"] // p,
        plan["width"] // p,
        lh,
        lw,
    )
```

</details>

第 167 行先算出缩放计划。第 176–183 行返回原始像素张量、计划和网格尺寸。这里 `torch.from_numpy(image)` 让 CPU 上的张量引用像素数组，和设备上传是两件事。缩小比例超出支持范围时，第 172 行返回 `None`，[调用方会在 CPU 上准备图块](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L81-L87)。

### 上传时间由编码器决定

[SGLang · deepseek_v4.py 第 5216–5223 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/models/deepseek_v4.py#L5216-L5223)

![deepseek_v4.py 红框标出第 5218 至 5221 行，允许编码器推迟图像搬运](plates/code-19-deepseek_v4-5216.png)

<details>
<summary>展开源码 · 允许编码器推迟图像搬运</summary>

```python
    self.vision = AscendViT(args)
    self.aligner = AscendAligner(args)
    # Upload RGB groups only when the encoder consumes them.
    self.defer_mm_feature_move = (
        envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get()
    )
else:
    self.vision = ViT(args)
```

</details>

模型在 NPU 分支设置 `defer_mm_feature_move`。这一版开关的名字里保留了 `GPU`，本次 [Ascend 启动配置](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/launch-sg.sh) 也把它设成了 1。含义是允许编码器等到要处理这一组图时再搬数据。

[SGLang · mm_schedule.py 第 294–308 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L294-L308)

![mm_schedule.py 红框标出第 304 至 308 行，编码器接管时跳过通用搬运](plates/code-19-mm_schedule-294.png)

<details>
<summary>展开源码 · 编码器接管时跳过通用搬运</summary>

```python
"""Wait for feature readiness and upload unless the encoder defers the move."""
defer_move = _can_skip_pre_embed_feature_move(data_embedding_func)
if host_offload_event is not None and any(
    isinstance(item.feature, torch.Tensor) and item.feature.is_cpu for item in items
):
    if defer_move or device.type != "cuda":
        # Deferred encoders can read CPU subsets of a mixed-device batch.
        host_offload_event.synchronize()
    else:
        torch.cuda.current_stream(device).wait_event(host_offload_event)
if defer_move:
    return
for item in items:
    if isinstance(item.feature, torch.Tensor) and item.feature.device != device:
        item.feature = item.feature.to(device, non_blocking=True)
```

</details>

[图像缓存缺失时](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L133-L140)，框架会调用这段通用搬运逻辑。第 295 行[检查编码器是否接管搬运](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L268-L278)。接管时，第 305 行就返回了。单独搜到第 308 行的 `non_blocking=True`，很容易把没走到的代码当成本次上传路径。

[SGLang · vision_inputs.py 第 44–53 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L44-L53)

![vision_inputs.py 红框标出第 49 至 52 行，按缩放计划区分像素与图块](plates/code-19-vision_inputs-44.png)

<details>
<summary>展开源码 · 按缩放计划区分像素与图块</summary>

```python
def prepare(item):
    item.reconstruct(device.index)
    pixels = torch.as_tensor(item.feature, device=device)
    metadata = item.model_specific_data
    # Both raw RGB and packed patches are uint8. Only RGB has a resize plan.
    if (plan := metadata.get(GPU_PLAN_KEY)) is not None:
        pixels = materialize_image_npu(pixels, plan)
    elif pixels.dtype == torch.uint8:
        pixels = normalize_patches(pixels)
    return pixels.to(dtype)
```

</details>

真正准备这张图时，第 46 行要求张量在目标设备上。如果特征仍在 CPU，这一步就涉及搬运。接着按元数据分两条路。

- **有缩放计划。** 手上是 RGB 像素。[设备端实现](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L346-L361)按需缩放、补边、切块并归一化。
- **没有计划且是八位整数。** 手上已经是排好的图块，直接归一化。只凭 `uint8` 这个数据类型无法区分两条路。

对这张猫图，解码后原始 RGB 占 574 × 424 × 3 = **730,128 字节**。补边后若把全部图块按八位整数传输，则有 644 × 476 × 3 = **919,632 字节**。这两个数按形状推算，只算像素载荷。换成一张需要大幅缩小的原图，先在 CPU 缩小再上传反而可能省下很多传输量。

## 5. 多图请求里的两条设备流

回到实现。上面的 4 ms 和 7 ms 是教学假设。下面读的是 Ascend 950 系列多图分支，准备一组图时除了 CPU 参与，还有搬运和设备侧的图像处理。开头实测的单图请求只用到第一组。

### 一组可以包含多张图片

[SGLang · vision.py 第 563–579 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L563-L579)

![vision.py 红框标出第 575 至 579 行，首组直接准备，后续各组检查输入条件](plates/code-19-vision-563.png)

<details>
<summary>展开源码 · 首组直接准备，后续各组检查输入条件</summary>

```python
def prepare_image_groups(model, items, prepare):
    """Pack compatible images and overlap later host RGB uploads on Ascend 950."""
    multi = len(items) > 1 and model.vision.uses_ascend_attention
    arch35 = multi and npu_utils.is_npu_arch35()
    pack = (
        multi
        and (arch35 or npu_utils.is_npu_arch22())
        and model.image_start.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and model.vision.can_pack_images()
    )
    grids = [get_vit_grid(item) for item in items]
    for span in image_group_slices(grids, _MAX_PACKED_PATCHES if pack else 0):
        batch = items[span]
        if not arch35 or span.start == 0 or not all(map(_is_host_rgb, batch)):
            yield grids[span], [prepare(item) for item in batch]
            continue
```

</details>

第 565 行先看这次要编码的图片是否多于一张，以及模型是否使用 Ascend 注意力。第 567–573 行再判断能否把多张图打包计算。**能否打包**和**是否走另一条上传流**是两个判断。

例如，同样大小的猫图来自不同输入，假设都需要编码且允许打包。每张 1,564 个图块，这一版[每组预算](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L66-L71)是 8,192 个图块。[分组函数](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L525-L546)顺序累加，兼顾注意力布局。

- 两张只有 3,128 个图块，可以同属第一组。第 577 行见到 `span.start == 0`，整组直接准备。
- 六张共 9,384 个图块。前五张占 7,820，第六张另起一组。现在才有机会让第六张的准备和前五张的编码同时进行。

这里数的是**真正交给编码器的输入项**。图片已经命中缓存，或批内重复项被合并时，要先从待编码列表里扣掉。后续组还要求满足 `arch35`，并且[组内每一项都带有缩放计划、特征仍是 CPU 张量](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L554-L560)。这个分支不能直接套到 Ascend 910C。

### 两个方向的等待

假设有甲、乙、丙三组，乙和丙都满足条件。`current` 是当前负责视觉计算的流，`upload` 是另一条设备流，负责准备后续输入。图中线段只画依赖顺序，真正能重叠多长要看采集。

![计算流负责甲组准备和三组编码，上传流准备乙、丙。编码乙要等乙准备完成，准备丙要等甲编码结束。](plates/pipe-streams.png)

[SGLang · vision.py 第 581–592 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L581-L592)

![vision.py 红框标出第 584 至 588 行，在上传流上准备并登记计算流的使用](plates/code-19-vision-581.png)

<details>
<summary>展开源码 · 在上传流上准备并登记计算流的使用</summary>

```python
device = model.image_start.device
current = torch.npu.current_stream(device)
upload = _image_stream(device)
with torch.npu.stream(upload):
    patches = [prepare(item) for item in batch]
current.wait_stream(upload)
for tensor in patches:
    tensor.record_stream(current)
# Fence the next upload before enqueuing this group's ViT work.
# This keeps at most one group in flight ahead of the caller.
upload.wait_stream(current)
yield grids[span], patches
```

</details>

第一次读这段代码，可以先把 `yield` 当作“把这一组交给外面的循环，等它回来拿下一组”。按乙组走一次。

1. **第 584–585 行。** CPU 把乙的准备工作交给 `upload` 流。此时甲的编码已经提交到 `current`，可能还没算完。
2. **第 586 行。** `current.wait_stream(upload)` 给计算流后面的工作加上条件。乙准备好之后，计算流才能用它。已经排在前面的甲可以继续算。
3. **第 587–588 行。** `record_stream(current)` 告诉内存分配器，这块为乙准备的存储还会被计算流使用。前一步解决“什么时候能读”，这一步解决“什么时候可以把这块内存重新分给别人”。
4. **第 591–592 行。** `upload.wait_stream(current)` 约束上传流后面的工作。执行到这里，计算流上已有甲的编码和对乙准备完成的等待，**乙的编码还没有提交**。随后 `yield` 把乙交给外面的循环。

[SGLang · vision_inputs.py 第 67–76 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L67-L76)

![vision_inputs.py 红框标出第 68 至 71 行，取得一组图片后才调用视觉编码器](plates/code-19-vision_inputs-67.png)

<details>
<summary>展开源码 · 取得一组图片后才调用视觉编码器</summary>

```python
spans = []
for grids, patches in prepare_image_groups(model, items, prepare):
    if len(grids) == 1:
        h, w = grids[0]
        spans.append(project(vision_forward(patches[0], h, w), h, w))
        continue
    outputs = model.vision.forward_packed(patches, grids)
    # Align and assemble separately: odd grid borders must not share
    # pixels and each entry in the embedding cache must own its storage.
    spans.extend(project(x, h, w) for x, (h, w) in zip(outputs, grids, strict=True))
```

</details>

第 68 行取到乙，才会在第 71 行或第 73 行提交乙的视觉编码。等循环再回来取丙，上传流只需等到前面设置的那个位置。因此准备丙可以赶在乙的编码完成前开始，又不会一直往前准备很多组。

这两个 `wait_stream` 看起来互相等待，关键在于**每次只等对方在那一刻已经提交的工作**。把第 591 行挪到乙的编码提交之后，丙就得多等乙算完。两个版本即使输出完全一样，时间线上也会差出一段重叠。

要在自己的服务上验证，先记下缓存之后每组包含的图片和图块数。找到确实分成两组以上的请求，再在 MindStudio 中展开两条流，对齐乙组上传和甲组编码的起止时刻。若上传流里还有缩放、切块等计算，应把主机到设备的拷贝（H2D）和这些计算分别量。两条流可能争用同一批计算资源，最终还要看最后一组何时算完。

## 6. 预填充结束时的等待

图片编码完成后，语言模型会把图文输入一起读完，计算出第一个输出。这一轮通常叫预填充（Prefill）。等到这里，CPU 有一件必须拿到实际数值才能做的事，例如判断刚生成的编号是否为结束符。

[SGLang · batch_result_processor.py 第 529–538 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L529-L538)

![batch_result_processor.py 红框标出第 533 至 534 行，在读取前等待拷贝完成事件](plates/code-19-batch_result_processor-529.png)

<details>
<summary>展开源码 · 在读取前等待拷贝完成事件</summary>

```python
kv_ops: List[Callable[[], None]] = []
checkpoint_reqs: List[Req] = []

if self.is_generation:
    if result.copy_done is not None:
        result.copy_done.synchronize()
    auxiliary_output_starts = self.snapshot_auxiliary_output_starts(
        batch, result
    )
    auxiliary_output = result.auxiliary_host_output
```

</details>

第 533–534 行在有 `copy_done` 事件时，等待对应的结果拷贝完成。前面提交投影时，CPU 只需要知道设备张量放在哪里。现在 CPU 要读回来的值，就需要这道保证。“事件”可以理解成在流中记下的一个完成标记。如果拷贝早已完成，走到这里也可能很快就返回。只数代码里有几个 `synchronize()`，看不出实际等了多久。

### 调度器处理上一批结果的时机

这份采集设置了 `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1`。它改变的是下面这个选择。

[SGLang · scheduler.py 第 2702–2710 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2702-L2710)

![scheduler.py 红框标出第 2704 至 2710 行，预填充批次提前处理结果](plates/code-19-scheduler-2702.png)

<details>
<summary>展开源码 · 预填充批次提前处理结果</summary>

```python
# A prefill's result goes early, for its TTFT. Under DP, is_extend_in_batch is
# synced, so all ranks decide the same (no deadlock).
if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
    if self.require_mlp_sync:
        last_batch_is_extend = last_batch.is_extend_in_batch
    else:
        last_batch_is_extend = last_batch.forward_mode.is_extend()
    if last_batch_is_extend:
        return True
```

</details>

上一个批次包含预填充时，返回 `True`。需要多组进程协同时，读的是各组已对齐的 `is_extend_in_batch`，使大家对处理顺序作出一致决定。

[SGLang · scheduler.py 第 2645–2650 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2645-L2650)

![scheduler.py 红框标出第 2648 至 2649 行，先取上一批结果](plates/code-19-scheduler-2645.png)

<details>
<summary>展开源码 · 先取上一批结果</summary>

```python
process_last_batch_early = self.should_process_last_batch_early(
    self.last_batch
)
if process_last_batch_early:
    pop_and_process()
    # Opportunistic flush at the early-processing sync boundary:
```

</details>

返回值为真，第 2649 行就取出并处理上一批结果。[挑选下一批](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2658-L2664)发生在它后面。这样，首个输出可以先进入结果处理。

[SGLang · scheduler.py 第 2666–2678 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2666-L2678)

![scheduler.py 红框标出第 2675 至 2678 行，常规分支在提交后处理上一批结果](plates/code-19-scheduler-2666.png)

<details>
<summary>展开源码 · 常规分支在提交后处理上一批结果</summary>

```python
# Launch the current batch
if batch:
    batch_result = self.run_batch(batch)
    # Fence result processing behind this forward's shared reads.
    self._apply_war_barrier()
    self.inflight_steps.push(InflightStep(batch.copy(), batch_result))
else:
    self._sched_idled = True

# Process the last batch
if self.last_batch:
    if not process_last_batch_early:
        pop_and_process()
```

</details>

走常规重叠路径且有下一批时，第 2668 行先提交当前批次，随后第 2678 行处理上一批。此时设备可能在算新的一批，CPU 正在处理上一批的结果。若已经提前处理过，第 2677 行会跳过这一步。

因此这次采集可以同时看到两件事。调度器选择优先处理预填充结果，视觉层内部仍可提前提交投影。前者决定**哪一批先处理**，后者决定**一次前向里何时提交下一项计算**。比较用户收到首段文字的时间，可以接着看[调度与首 Token 延迟的实测](https://github.com/AkiYangDev/sglang/issues/59)。

## 7. 用同一份采集复算

[32 组相对时间戳](pipeline/spans.csv) · [复算脚本](pipeline/measure.py) · [原始采集 sg-r0.zip](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)

把 `measure.py` 和 `spans.csv` 放在同一目录，进入这个目录运行。只用 Python 标准库，无需 NPU 或模型权重。

```bash
python3 measure.py
```

需要从数据库独立核对时，把 `sg-r0.zip` 也放到这里，保留原压缩包。

```bash
python3 measure.py --verify sg-r0.zip
```

第二条命令会提取 SQLite 数据库，以只读方式查询。每一行都和 CSV 一致，才会输出 `DB matches spans.csv`。下面是随文数据的实际输出。

```text
pair 16, stream 57, microseconds relative to NPU attention start
event            start       end  duration
fia_rotary     -89.906   -75.192    14.714
fia_host       -71.386    -9.036    62.350
fia_workspace  -39.446   -25.366    14.080
fia_put        -16.346   -12.526     3.820
fia_get         -8.366     8.374    16.740
fia_device       0.000    59.709    59.709
proj_host        5.564    24.204    18.640
proj_put        18.934    22.634     3.700
proj_get        26.324    33.144     6.820
proj_device     59.731    74.561    14.830
pairs=32  overlap=32  fully_inside=31
intersection_us=649.053  projection_host_us=650.460
pre_fia_gap_ns  min=45403  median=52001  max=120578
pre_fia_total_us=1859.044  other_tasks=0
host_inside_pre_fia_us=1535.579
workspace_inside_pre_fia_us=452.130
put_inside_pre_fia_us=131.710
post_fia_gap_ns  min=22  median=22  max=22
```

`fia` 是注意力，`proj` 是投影。`host` 表示主机外层调用，`put` 和 `get` 是入队和取出下发，`device` 是设备计算。表中时间是微秒，CSV 保留整数纳秒。每一行各自以该次 FIA 的设备开始时间为零，不能跨行相减来计算两层之间的距离。

手算一次重叠，只取两个区间里较晚的起点和较早的终点。若终点更早，重叠按零算。

```text
第 16 次
CPU 投影     5.564 ───── 24.204
NPU 注意力   0.000 ───── 59.709
重叠时间     min(24.204, 59.709) − max(5.564, 0.000) = 18.640 µs
```

<details>
<summary>从数据库找到第 16 次调用和它对应的设备任务</summary>

在 MindStudio Insight 中导入解压后的采集，进入 Timeline。搜索 `npu::npu_fused_infer_attention_score`，在这次 `EXTEND` 内按开始时间找到第 16 条。和上面的截图核对，起点显示为 `283ms875us660ns`。放大到这个点前后约 200 µs，展开 PyTorch、CANN 和设备流 57，观察调用及其子项。

脚本通过记录之间的关联编号来配对。按名称找离得最近的一条，在主机提前提交很多任务时容易错配。

在 `PYTORCH_API` 表里可以查到两对嵌套调用。

- 注意力的外层是 `npu::npu_fused_infer_attention_score`，内层是 `aclnnFusedInferAttentionScoreV5`。
- 投影的外层是 `aten::linear`，内层是 `aclnnAddmm`。

把内层调用的 `connectionId` 对到 `CONNECTION_IDS.id`，再用查出的关联号匹配 `TASK.connectionId`，就能读到设备任务的 `globalTaskId`。

| 第 16 组 | 注意力 | 投影 |
| --- | ---: | ---: |
| 内层调用编号 | 13646 | 13647 |
| 关联号 | 21416 | 21421 |
| 设备任务编号 | 470 | 471 |

外层事件本身没有可直接用的编号。脚本先从设备任务反查内层调用，再找同一线程上完整包住它的外层事件。入队和取出下发有另一套关联号，例如投影的 7033 和 376 经映射都指向 1345873458。工作区查询按同一调用线程和时间范围匹配。每一步都要求唯一匹配。

这些编号和流号只用于复查这份文件。换一次采集，先重新确认流、任务名称和相邻关系。图回放时主机可能一次提交整段计算，也就未必能逐层找到相同的主机调用。

</details>

<details>
<summary>采集版本、输入和计时范围</summary>

- DeepSeek V4.1 Flash 1214 原始权重，八卡 Ascend 950DT，CANN 9.3.0.P036 B226。[SGLang 98dcd6e](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a) 和 [sgl-kernel-npu fed157c](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)。源码截图均取自上面链接对应的 SGLang 版本，红框为阅读标注。
- 注意力 DP8、TP1，专家 EP8。使用 eager 逐项执行，启用视觉融合和设备图像预处理，关闭视觉图回放、思考、投机解码、前缀复用及图像缓存。启动时同时设置了 `--enable-prefill-delayer` 和 `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1`。
- [本轮请求记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-profile.jsonl)中，单图并发 8，每条生成 2 个 token。这里只分析其中 rank 0 的视觉任务。32 次调用来自一条输入的不同层，不能当成 32 条独立请求。采集本身会影响主机耗时，文中的微秒数不用于推算线上吞吐。

</details>

回到第一张图。以后看到 CPU 返回和 NPU 开始之间隔了很久，先把**同一条流的前一个任务**也选中。前一个任务仍在执行，就看下一项是否已经准备好。前一个任务早已结束，再沿着入队、下发和流等待往回查。这次沿投影往前多看了一项，就把排查位置从投影移到了注意力之前。
