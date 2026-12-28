# 多模态推理的精度验证与问题定位

给模型三张纯色图片，请它按顺序报出颜色。先发红、绿、蓝，再把第一张和第三张互换。下表保留了接口回答的原文。

| 图片顺序 | SGLang | vLLM Ascend |
| --- | --- | --- |
| 红、绿、蓝 | red, green, blue | red, green, blue |
| 蓝、绿、红 | blue, green, **green** | blue, green, **blue** |

蓝、绿、红这次，两个服务都答对了前两张。到了第三张，SGLang 重复了第二个颜色，vLLM Ascend 重复了第一个颜色。**它们错在同一个位置，给出的答案却不同。** 只凭这两行文字，还分不清是图片放错了，还是模型看到了正确的图片却选错了词。

**先跟住同一张红图。** 它在第一条请求中排第一，在第二条里排第三。它的像素应该相同，写进提示词的位置应该改变。等语言模型读完上下文，前面出现过的图片不同，预测分数也可能不同。

当时留下了请求摘要、回答和计数，缺少设备上的逐层向量与每一步选词前的分数。**这次错答的根因仍未确定。** 为了验证排查手段，我们又在 CPU 上故意做错两件事，先把图像块行列对调，再把红图里的一行换成蓝图的一行。原始记录和这两次实验分别回答不同的问题。

| 记录 | 可以查到哪里 |
| --- | --- |
| 原请求和回答（第 1、2 节） | 同一张红图换了顺序，图片字节和像素是否仍然相同 |
| CPU 对照（第 2、4 节） | 哪种测试图能暴露错序，哪一行写错了 |
| 下次采集（第 3、5、6 节） | 沿着设备输入、视觉特征和候选分数，缩小首次出现分歧的范围 |

## 1. 从接口记录里还原一次错答

这组检查使用 DeepSeek V4.1 Flash 1214，同一台八卡 Ascend 950DT，温度为 0，关闭思考和投机解码。两种图片顺序各发一次，先看每条请求本身。这样的样本量可以复查具体回答，还不足以给模型打准确率分数。

[测试客户端 · client.py 第 37–44 行](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L37-L44)

![client.py 红框标出第 41 至 44 行，按图片次序构造逆序请求](plates/code-12-client-37.png)

<details>
<summary>展开源码 · 按图片次序构造逆序请求</summary>

```python
"rgb": (
    ["red", "green", "blue"],
    "List each solid color in image order. Only output comma-separated English color names.",
),
"bgr": (
    ["blue", "green", "red"],
    "List each solid color in image order. Only output comma-separated English color names.",
),
```

</details>

第 38 行和第 42 行是图片顺序。两次提问完全相同，要求用逗号分隔英文颜色名。这里的 `bgr` 只是测试用例名，表示三张图的排列。**单张图片内部一直按 RGB 三个通道存储**，没有交换红蓝通道。

下面摘出 SGLang 调整调度组的逆序记录。为便于阅读，只保留排查用到的字段，时间单位为毫秒。

```json
{
  "prompt": 577,
  "output": 6,
  "finish": "stop",
  "content_ms": [
    331.6297298297286,
    595.0703599955887,
    720.0586998369545,
    844.4867399521172,
    968.8473499845713
  ],
  "text": "blue, green, green"
}
```

模型把文字拆成编号来处理，每个处理单元称为 token。一个英文单词可能拆成多个 token。`prompt` 是服务报告的输入位置数，`output` 是输出 token 数。`finish=stop` 表示这次正常停止。三组服务都报告了 577 个输入位置和 6 个输出 token。长度相同、请求完成，仍然可能答错。

### 六个输出 token，五次内容到达

[测试客户端 · client.py 第 130–145 行](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L130-L145)

![client.py 红框标出第 135 至 139 行，只给非空正文记录到达时间](plates/code-12-client-130.png)

<details>
<summary>展开源码 · 只给非空正文记录到达时间</summary>

```python
            if stop := choice.get("finish_reason"):
                row["finish"] = stop
            delta = choice["delta"]
            if delta.get("reasoning") or delta.get("reasoning_content"):
                raise ValueError("unexpected reasoning stream")
            if piece := delta.get("content"):
                first = first or now
                last = now
                parts.append(piece)
                row["content_ms"].append((now - start) * 1000)
if first is None or not ended or not row.get("output"):
    raise ValueError("missing content, usage or DONE")
row.update(
    ttft=(first - start) * 1000,
    text="".join(parts),
    tpot=(last - first) * 1000 / (row["output"] - 1)
```

</details>

第 135 行收到非空文字，才会在第 139 行记一次到达时间。`content_ms` 因此只有五项。`output` 则取自[接口返回的用量统计](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L119-L128)。一次流式消息可以包含多个 token，也可能有结束标记不显示在正文里。

这条记录只能把差异定位到**第三个颜色词**。不能拿第五个时间戳当作第五个 token 的生成时刻，也不能从显示出来的逗号和空格反推出第一处分歧的 token 编号。后面比较生成分数时，需要额外记录每一步的编号。

<details>
<summary>三组原始记录、请求参数与版本</summary>

[默认调度](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-check.jsonl) · [调整调度](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-check.jsonl) · [vLLM Ascend](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vl-check.jsonl) · [六条记录的摘录](accuracy/answers.json)

SGLang 两种调度设置在这两题上的回答相同。每组各两条，共六条。客户端在[检查模式](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L225-L227)下每次只发一条，最多生成 64 个 token，允许提前停止。文中没有混入性能测试里固定生成 16 个 token 的请求。

SGLang [98dcd6e](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a) 与 [sgl-kernel-npu fed157c](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)，vLLM Ascend [cf929ec](https://github.com/vllm-project/vllm-ascend/commit/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a) 与 vLLM [a29e776](https://github.com/vllm-project/vllm/commit/a29e776ce1705c3976f375441aec6cb2afed8f1f)。环境和启动参数见[八卡原始实验](https://github.com/AkiYangDev/sglang/tree/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/)。

</details>

## 2. 请求字节、像素和图像块

### 顺序互换前后的红图

[测试客户端 · client.py 第 57–73 行](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L57-L73)

![client.py 红框标出第 64 至 70 行，创建纯色图并按 PNG 编码](plates/code-12-client-57.png)

<details>
<summary>展开源码 · 创建纯色图并按 PNG 编码</summary>

```python
def make_body(directory, names, question, limit, fixed):
    content = []
    for name in names:
        if "." in name:
            raw = (directory / name).read_bytes()
            fmt = name.split(".")[-1]
        else:
            buf = io.BytesIO()
            Image.new("RGB", (384, 384), "lime" if name == "green" else name).save(
                buf, format="PNG"
            )
            raw = buf.getvalue()
            fmt = "png"
        data = base64.b64encode(raw).decode()
        content.append(
            {
                "type": "image_url",
```

</details>

第 65 行生成 384 × 384 的纯色图。代码把 `green` 换成 `lime`，因为在这里需要的是绿通道满值。最终三种颜色的像素分别为 `(255, 0, 0)`、`(0, 255, 0)`、`(0, 0, 255)`。每张图先存成 PNG，再编码为一段文本，随 JSON 请求发出。

这次复查碰到了一处差异。用同一段客户端代码在本机生成逆序请求，得到 **5,752 字节**，摘要与历史记录不同。逐张解码后，每个像素的颜色都对。把 PNG 的压缩数据改用标准 zlib 重新封装，保留图像内容，得到 **5,748 字节**。这一次，两种顺序的请求摘要都与当时三组记录逐一吻合。

| 请求顺序 | 请求体 SHA-256 前 12 位 | 红图在图片列表中的位置 |
| --- | --- | --- |
| 红、绿、蓝 | `ba7885c5ba87` | 第 1 张 |
| 蓝、绿、红 | `312d31d3f7ff` | 第 3 张 |

SHA-256 摘要是根据整份请求字节计算出来的一串值。即使图片看起来完全一样，换一种 PNG 压缩方式也可能改变它。上表是两次**不同**请求的摘要。应当横向对比同一顺序下各服务收到的请求，再单独核对正序第一张和逆序第三张。附件里的两个请求体是本次重建的，脚本核对完整的 64 位十六进制摘要，并逐字节检查三张 PNG 能否倒序对应。

<details>
<summary>客户端在哪一步记录请求摘要</summary>

[测试客户端 · client.py 第 177–190 行](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L177-L190)

![client.py 红框标出第 181 至 188 行，保留请求体的完整摘要](plates/code-12-client-177.png)

<details>
<summary>展开源码 · 保留请求体的完整摘要</summary>

```python
start = time.perf_counter()
await asyncio.gather(
    *(worker(count // concurrency) for _ in range(concurrency))
)
window = time.perf_counter() - start
rec = {
    "case": key,
    "stage": stage,
    "concurrency": concurrency,
    "count": count,
    "seconds": window,
    "sha256": hashlib.sha256(body).hexdigest(),
    "rows": rows,
}
```

</details>

第 188 行计算的是 `body` 的摘要。它包括图片、提问和采样参数。[发出 POST 时](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L97-L107)使用的也是这份 `body`。这一步能排除两套客户端发了不同内容的疑点。服务端如何解码、套用聊天模板、构造输入编号，还要继续核对。

[重建的正序请求](accuracy/rgb.json) · [重建的逆序请求](accuracy/bgr.json)

</details>

### 577 个输入位置的构成

图片进入视觉网络前，要切成许多小方块，代码里叫 patch。视觉网络输出的特征随后会合并，投影成语言模型可以接收的向量。每个输入位置对应一行向量。

用[这组视觉参数](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/test/registered/unit/multimodal/test_deepseek_v41_processor.py#L324-L331)和[尺寸计算代码](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L94-L116)，可以把一张图的数量从头算一遍。

| 所在位置 | 计算过程 | 数量 |
| --- | --- | ---: |
| 解码后 | 宽高各 384 | 384 × 384 像素 |
| 切块前 | 放大到 544，再向上对齐到 14 的倍数 | 546 × 546 像素 |
| 视觉网络入口 | 每块 14 × 14，横竖各 39 块 | 1,521 块 |
| 投影后 | 横竖各 3 块合为一格 | 13 × 13 格 |
| 语言模型的图片段 | 169 格、13 个换行、首尾各一个 | 184 行 |

三张图共占 `3 × 184 = 552` 行。用接口报告的 577 减去 552，还剩 25 个位置，供文字、模板等使用。**总数只告诉我们还剩多少位置，没告诉我们红图从哪一行开始。** 真正的起点要读服务端展开后的图片区间。

### 纯色图查不出的顺序错误

[SGLang · deepseek_v41_image_processing.py 第 137–145 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L137-L145)

![deepseek_v41_image_processing.py 红框标出第 139 至 144 行，按排、列重排图像块](plates/code-12-deepseek_v41_image_processing-137.png)

<details>
<summary>展开源码 · 按排、列重排图像块</summary>

```python
    image.paste(resized, (plan["left"], plan["top"]))
x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
x = ((x - 0.5) / 0.5).to(torch.bfloat16)
patches = (
    x.reshape(3, n_vit_h, p, n_vit_w, p)
    .permute(1, 3, 0, 2, 4)
    .reshape(n_vit_h * n_vit_w, 3, p, p)
)
return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w
```

</details>

以 SGLang 的 CPU 参考实现为例。第 138 行把颜色通道放到前面，接着把像素归一化到 −1 到 1。第 140 至 142 行先拆出「块在第几排、块内第几行、块在第几列、块内第几列」，再把块的排号和列号移到最前。最后得到 `[1521, 3, 14, 14]`，也就是 1,521 个按顺序排列的小块。

我用两份固定版本的 CPU 处理函数核对了这三张图。输出的网格、形状、数据类型和 BF16 像素值全部相同。BF16 是这里保存每个数用的 16 位浮点格式。随后在其中一份结果上**故意交换块的排号和列号**，保留每块内部的像素顺序。

![CPU 对照实验。浅色表示该处内容相同，深色表示内容有变化。纯色图的全部位置都相同，坐标图只有对角线上的 39 块相同。](plates/acc-transpose.png)

左边看不出任何错误。整张图只有一种颜色，每块看起来都一样。右边换成一张 546 × 546 的测试图，红通道随横坐标变化，绿通道随纵坐标变化。交换块顺序以后，只有排号等于列号的 39 块还在原位，其余 **1,482 块**都能检出差异。

所以，红绿蓝三张图适合查整图顺序和通道交换。要查图内位置，再加一张带坐标变化的图。要查缩放和补边，还要加一张长宽不同、边缘有明显标记的图片。本次故意交换顺序的实验只验证了第二种检查。

<details>
<summary>vLLM 的 CPU 参考实现与 SGLang 的 NPU 入口</summary>

[vLLM · mm_preprocess.py 第 170–181 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/deepseek_v41/common/mm_preprocess.py#L170-L181)

![mm_preprocess.py 红框标出第 172 至 178 行，NumPy 布局转换与归一化](plates/code-12-mm_preprocess-170.png)

<details>
<summary>展开源码 · NumPy 布局转换与归一化</summary>

```python
assert do_rescale == do_normalize
pixels = np.asarray(image, dtype=np.uint8)
patches_np = np.ascontiguousarray(
    pixels.reshape(n_vit_h, p, n_vit_w, p, 3)
    .transpose(0, 2, 4, 1, 3)
    .reshape(n_vit_h * n_vit_w, 3, p, p)
)
if do_normalize:
    patches = torch.from_numpy(_NORMALIZE_LUT[patches_np]).view(torch.bfloat16)
else:
    patches = torch.from_numpy(patches_np)
return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w
```

</details>

vLLM 先按块排列像素，再在第 178 行查归一化表。两套 CPU 代码执行顺序不同，比较前要让布局和数据类型对齐。这里核对的是普通 PIL 输入。

[SGLang · vision_inputs.py 第 44–53 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L44-L53)

![vision_inputs.py 红框标出第 48 至 52 行，区分 RGB 缩放计划与已切好的块](plates/code-12-vision_inputs-44.png)

<details>
<summary>展开源码 · 区分 RGB 缩放计划与已切好的块</summary>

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

SGLang 的 NPU 路径还要看 `GPU_PLAN_KEY`。有计划时，`uint8` 数据可以是尚未缩放的 RGB 像素。没有计划时，`uint8` 也可能已经排成图像块。把前者和后者直接作差没有意义。应在[设备缩放、补边、切块、归一化](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L346-L362)完成后，拿真正送进视觉网络的张量与 CPU 参考值比较。

这次 CPU 复核没有执行这些 NPU 算子。它给出了可供上机对照的输入，原错答对应的设备张量仍需另采。

</details>

## 3. 复测时保留视觉网络的中间结果

图像块经过视觉 Transformer（ViT）后，每一块都带上了同一张图中其他区域的信息。投影层再把这些特征整理成语言模型需要的宽度。这时可以让同一张红图走两遍，第一遍单独编码，第二遍放在三图末尾。在这个模型的独立图片编码路径里，别的照片不该改变红图所能看到的画面。

[SGLang · vision_tower.py 第 268–276 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L268-L276)

![vision_tower.py 红框标出第 270 至 274 行，按原始块数拆回每张图](plates/code-12-vision_tower-268.png)

<details>
<summary>展开源码 · 按原始块数拆回每张图</summary>

```python
def forward_packed(self, patches, grids):
    """Batch independent images for Ascend TND attention, without padding."""
    grids = tuple(grids)
    sizes = [h * w for h, w in grids]
    if sizes != [x.shape[0] for x in patches]:
        raise ValueError("Each image must contain exactly h * w patches")
    return self._encode(torch.cat(patches), grids).split(sizes)

def _encode(self, patches, grids):
```

</details>

第 271 行算出每张图有多少块。第 274 行先把几张图接在一起计算，再按原长度拆开。如果三张图真的进了同一组，三段长度都是 1,521，累计终点是 1,521、3,042、4,563。还要看[每图的坐标与注意力边界](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L285-L307)。坐标要从每张图自己的左上角开始，注意力也不能跨图。

实际执行时先查[分组入口](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L67-L77)。如果红图单独执行，或者已经从缓存取到结果，就不会出现上面那组三个终点。记录里要给每份张量标明原图、出现次序和实际执行组，不能只写「第三份输出」。

### 一次只改一个条件

| 对照 | 保持相同 | 主要检查 |
| --- | --- | --- |
| 同一条请求连续跑两次 | 权重、输入、路由、缓存状态、执行方式 | 同一环境本身能否重复 |
| 同一请求逐图算，再打包算 | 图片、顺序、输入块、数据类型 | 每张图的注意力边界、拆分与投影 |
| 打包时把红图移到另一端 | 图片集合、网格、执行配置 | 按图片身份对齐后，偏差跟着图走还是跟着位置走 |
| 同一请求先冷后热 | 请求、模型版本和工作进程 | 缓存键、保留结果和命中后的写入顺序 |

比较时先抓三个位置就够用，分别是视觉网络入口、最后一个视觉层的输出、投影层的输出。入口就不同，回到第 2 节。入口一致而末层不同，增加中间层的采样点。末层一致而投影结果不同，检查投影时的网格边界和补齐方式。

以 32 层为例，先保存第 16 层。如果第 16 层已出现偏差，再查第 8 层。若第 16 层落在允许范围内，就往后查第 24 层。这样可以快速缩小范围。**误差可能在后面的层里缩小**，所以要确认最早出现差异的位置，还得回看此前各层，不能只看几个中点。

<details>
<summary>同一张图的两份向量不完全相同时，先读这四个数</summary>

下面是[另一组单图视觉复核](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/cross-check.json)中 `single` 的真实记录。样本是猫图，版本和[测试范围](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/README.md)与开头的颜色题不同。这里用它说明几个数各自能告诉我们什么。

| 记录 | 读法 |
| --- | --- |
| `shape = [206, 5120]` | 206 个位置，每个位置有 5,120 个分量 |
| `mae = 0.000753` | 逐个分量求差的绝对值，再取平均 |
| `max_abs = 0.084473` | 所有分量中最大的绝对差 |
| `cos = 0.998314` | 把整张表拉成一个长向量后，比较两份结果的方向 |

先查形状和数值是否有限，再找误差最大的行。最大值出现在图像内容、换行还是边界，排查方向不同。对同一份缓存向量的复制，如果没有类型转换，可以逐值相等作为预期。换了矩阵乘法形状或融合算子时，先用固定参考实现和已验收样本建立误差范围，再验证真实任务。余弦相似度接近 1，表示两份向量指向接近。把整份向量乘以 2，余弦仍是 1，绝对误差却会改变。这里的数值不能直接拿来当其他模型的验收线。

</details>

## 4. 一行向量写错以后

前面的检查把图片跟到了视觉网络的输出。接下来单独验证一次写入，先用肉眼就能认出的标记代替真实特征。

[SGLang · vision_inputs.py 第 144–154 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L144-L154)

![vision_inputs.py 红框标出第 146 至 150 行，逐张核对图像向量的形状](plates/code-12-vision_inputs-144.png)

<details>
<summary>展开源码 · 逐张核对图像向量的形状</summary>

```python

# Reject malformed results before admitting any entry. In particular,
# copy_ would silently broadcast a width of one to the entire row.
for item, rows in zip(misses, outputs, strict=True):
    start, end = item.offsets[0]
    expected = (end - start + 1, hidden_size)
    if rows.shape != expected:
        raise ValueError(
            f"Expected image embedding of shape {expected}, got {tuple(rows.shape)}"
        )
return outputs
```

</details>

SGLang 按图检查行数和每行的宽度。第 148 行用 `end − start + 1`，因为这里的末位也属于图片。检查宽度还能挡住一种隐蔽错误，只有一列的结果有时会被自动扩展，填满整行。

假如把红图的一行换成蓝图的一行，形状仍然完全正确。下面故意制造一次这样的错误，看看它在整张表里有多显眼。

### 错一行，整图相似度仍有 0.994565

实验用六种简单标记分别表示红、绿、蓝、开头、换行和结尾。每种标记只有一个分量为 1，其他分量为 0。比如红是 `[1,0,0,0,0,0]`，蓝是 `[0,0,1,0,0,0]`。这些是用来检查位置的假数据，没有用模型权重。

给一张红图排好 184 行，把下标 34 那一行从红色换成蓝色。红色的 1 在第一列，蓝色的 1 在第三列，逐列相乘再求和得到 0。两行的长度都是 1，所以这一行的余弦相似度为 0。

再把整张图的 184 行首尾接起来，算一次余弦相似度。其余 183 行各贡献 1，错行贡献 0。两个长向量各有 184 个 1，长度都是 √184。于是整图相似度为 `183 ÷ (√184 × √184) ≈ 0.994565`。

这个分数来自等长的测试向量。真实特征里各行的长度不同，整图余弦也会受各行大小影响。排查拼接错误时，保留失败行的下标，比再多报几位小数更有用。

![示例错误位于图片第 2 排第 5 列。在完整图片段中是第 34 行，在未读部分是第 14 行，在模拟请求中是第 405 位。](plates/acc-row.png)

图中所有编号从 0 开始。第 0 行放图片开头，之后每排有 13 个格子和 1 个换行。红色格子前有两排，当前排又跳过五格，所以是 `1 + 2 × 14 + 5 = 34`。

为了让位置都能手算，这里另造一条 **556 个位置的测试输入**。三张图各占 184 行，在三图前后和两个间隙各放一个文字位置。原始记录只给出了 577 个输入位置，没有给出每张图的起点，不能套用这个例子的绝对编号。

| 图片 | 图片前一个文字的位置 | 图片占用的位置（含首尾） |
| --- | ---: | ---: |
| 蓝 | 0 | 1 至 184 |
| 绿 | 185 | 186 至 369 |
| 红 | 370 | 371 至 554 |

最后一个文字在第 555 位。

第三张图从 371 开始，图内第 34 行就落在请求第 **405** 位。若上一轮已经读了第三张图的前 20 行，这一轮的未读部分从请求位置 391 开始，错误变成未读部分的第 **14** 行。

### 完整图片和剩余切片的起点

[SGLang · mm_schedule.py 第 330–337 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L330-L337)

![mm_schedule.py 红框标出第 332 至 333 行，把请求区间换成图内行号](plates/code-12-mm_schedule-330.png)

<details>
<summary>展开源码 · 把请求区间换成图内行号</summary>

```python
if len(item.offsets) == 1:
    start, end = item.offsets[0]
    local_start = max(start, chunk_start) - start
    local_end = min(end + 1, chunk_start + chunk_len) - start
    assert 0 <= first_row <= local_start <= local_end <= first_row + emb.shape[0], (
        f"{first_row=} {local_start=} {local_end=} {emb.shape=}"
    )
    return emb[local_start - first_row : local_end - first_row], local_end
```

</details>

第 332、333 行把请求区间换算到图片内部。第 337 行还要减去 `first_row`，它表示手上这块存储从原图哪一行开始。

- 保存着完整的 184 行时，`first_row = 0`，去第 34 行找。
- 只保存了余下 164 行时，`first_row = 20`，去第 14 行找。

本次在 CPU 上调用固定版本的 [pack_image_span](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L24-L35) 和 [_slice_item_chunk](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L323-L337)，检查了 184 行之间全部 **183 个切分点**。未注入错误时，两种存储方式都能拼回原表。注入错误后，前 20 行仍然一致，未读部分只报出第 14 行。

<details>
<summary>源码对照 · 从一张图的投影结果到批内写入位置</summary>

[SGLang · vision_inputs.py 第 24–35 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L24-L35)

![vision_inputs.py 红框标出第 33 至 35 行，每排加换行，整张加边界](plates/code-12-vision_inputs-24.png)

<details>
<summary>展开源码 · 每排加换行，整张加边界</summary>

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

第 33 行恢复网格，第 34 行给每排添加换行，第 35 行接上图片的开头和结尾。这就是上面计算第 34 行时额外加 1、每排按 14 计数的原因。

[SGLang · vision_inputs.py 第 155–169 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L155-L169)

![vision_inputs.py 红框标出第 165 至 168 行，计算图片在本批中的起点](plates/code-12-vision_inputs-155.png)

<details>
<summary>展开源码 · 计算图片在本批中的起点</summary>

```python

cached = mm_schedule._batch_encode_per_image_misses(
    embedder, requests, device, encode_misses=encode_batch
)
spans = []
# Text-only requests also contribute rows to the packed input.
bases = list(accumulate(extend_lens, initial=0))
for req in requests:
    # The scheduler slices cached or retained rows. Only the destination
    # offset differs from the general path, which concatenates the chunks.
    chunks = mm_schedule._assemble_per_image_chunk(req, cached)
    for (item, _, _, _), chunk in zip(req.overlapping, chunks, strict=True):
        offset = max(item.offsets[0][0] - req.extend_prefix_len, 0)
        spans.append((bases[req.req_idx] + offset, chunk))
return spans
```

</details>

第 161 行累加本轮各请求的长度。假如这条请求前面还有一条纯文本请求，它虽然不消耗图片，却同样占据批内行号。第 168 行把前面请求占用的行数也加进来。具体数字见[图文混排的分块示例](https://github.com/AkiYangDev/sglang/issues/63)。

[SGLang · vision_inputs.py 第 190–200 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L190-L200)

![vision_inputs.py 红框标出第 195 至 198 行，把图片写到目标行](plates/code-12-vision_inputs-190.png)

<details>
<summary>展开源码 · 把图片写到目标行</summary>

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

第 196 行先取文本向量。第 198 行从目标起点选出一段连续的行，再写入图片向量。排查这一步时，同时保存写入前的来源行、目标区间和写入后对应的行。若来源行正确、目标行错位，继续查偏移和批次顺序。若两边逐值一致，就保留这份证据，继续跟到模型入口。

</details>

## 5. 从第一个不同的输出回查候选分数

假设两边都已经输出了 `blue, green,`，接下来一边选了 green，另一边选了 blue。要比较的是**刚读完同一段前文、还没选出这个词**时的分数。如果让两边各自再写一步，输入已经不同。此处用英文词展示先后顺序，实际采集要按分词器给出的 token 编号逐个对齐。

[SGLang · deepseek_v4.py 第 5508–5519 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/models/deepseek_v4.py#L5508-L5519)

![deepseek_v4.py 红框标出第 5508 至 5514 行，把输入编号和向量一起传给模型](plates/code-12-deepseek_v4-5508.png)

<details>
<summary>展开源码 · 把输入编号和向量一起传给模型</summary>

```python
input_ids, input_embeds = self.prepare_language_model_inputs(
    input_ids, forward_batch, input_embeds
)
with get_attn_tp_context().maybe_input_scattered(forward_batch):
    hidden_states = self.model.forward(
        input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
    )
if not self.pp_group.is_last_rank:
    return hidden_states

return self._postprocess_output(hidden_states, input_ids, forward_batch)
```

</details>

第 5508 行准备两份输入，`input_ids` 是编号，`input_embeds` 是向量。两者一起传入语言模型。DeepSeek V4.1 还会用图片编号区分图文位置，影响 [Engram 文本历史和视觉专家路由](https://github.com/AkiYangDev/sglang/issues/53)。只核对图片向量，仍可能漏掉编号或位置错误。

这一段的对照条件要换一下。查视觉编码时，可以比较同一张图单独出现和放在第三位的结果。查语言模型时，要让两边看到**同样的图片顺序、同样的提问、同样的已生成内容**。拿正序和逆序两条请求的预测分数直接比较，前面的上下文本来就不同。

### 用同一段前文重放分歧位置

假设两边共同输出了屏幕上的 `blue, green,`，随后一边说 green，另一边说 blue。要先拿到实际生成的 token ID 序列，逐个比较，找到第一个不同的位置。屏幕上相同的文字也可能有不同的切分方式。

1. 把图片顺序和两边共同的 token 前缀固定住。对照时直接使用共同的编号，避免把显示文字重新分词。
2. 让两边在这个位置各算一次，保存选择前的候选编号和对应分数。模型给词表中各候选的原始分数叫 logits。若另有屏蔽词、惩罚等处理，同步保留处理前后的分数。
3. 比较第一个不同位置。若还要比较后续位置，每一步都给两边喂入同一份参考编号。让它们各自续写，之后的差异会混入不同上下文的影响。

[SGLang · sampler.py 第 206–218 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/layers/sampler.py#L206-L218)

![sampler.py 红框标出第 212 至 214 行，贪心选择使用候选分数](plates/code-12-sampler-206.png)

<details>
<summary>展开源码 · 贪心选择使用候选分数</summary>

```python
if sampling_info.facts.all_greedy:
    _trace_e2e_sampler("greedy_enter")
    if _use_aiter and not _disable_aiter_greedy_sample:
        batch_next_token_ids = torch.empty(
            logits.shape[0], device=logits.device, dtype=torch.int32
        )
        _aiter_greedy_sample(batch_next_token_ids, logits)
    else:
        batch_next_token_ids = sampler_argmax(logits)
    _trace_e2e_sampler(
        "greedy_returned", output_shape=tuple(batch_next_token_ids.shape)
    )
    if return_logprob:
```

</details>

第 206 行判断这一批是否都走贪心选择。第 214 行的 `sampler_argmax` 挑出分数最大的编号。两边选中同一个编号却显示不同文字，检查词表、停止符和流式拼接。如果选择前的候选分数就已经分开，往前比较[输出层](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/models/deepseek_v4.py#L5604-L5614)和语言模型隐藏状态。

### 同样的数值偏差，两种选择结果

![教学算例。两次都让候选 A 减少 0.03、B 增加 0.03。原本相差 0.50 时排名保持，原本相差 0.04 时排名发生变化。](plates/acc-scores.png)

这是手算的分数，原始颜色题没有保存 logits。左边原来相差 0.50，变化后 A 仍然领先。右边只差 0.04，变化后 B 反超。排查这类差异时，记下第一名领先了多少，往往比只报一个最大误差更容易解释最终选择。

更一般地，在同一个有效候选集合上，如果**每个候选**的分数变化都不超过 ε，那么第一名最多下降 ε，竞争者最多上升 ε。原来的领先幅度严格大于 2ε，贪心选择就不会变。反过来，差距较小只说明有翻转的可能。只抓了前几个候选时，无法据此给整个词表的误差作保证。

## 6. 回到蓝、绿、红这条请求

现在可以把已经核实的现象和仍缺的证据分开。

| 检查位置 | 这次能确认的内容 |
| --- | --- |
| 请求和原图 | 两份请求体与历史摘要吻合。逆序第三张 PNG 和正序第一张逐字节一致，像素是红色。 |
| CPU 参考预处理 | 三张纯色图的两套参考输出逐值相同。人为交换图像块行列后，纯色图没有检出错误，坐标图能检出。 |
| 设备输入与视觉特征 | 原始颜色请求没有逐层留存。CPU 结果不能代替设备上的实测。 |
| 拼接与切片 | 测试向量通过 183 个切分点。原始请求中第三张图具体写到了哪里，仍需采集。 |
| 生成结果 | 两套服务都把最后一种颜色答错，且给出了不同答案。首个不同 token 和分数差距未知。 |

如果只能再采一轮，优先把逆序请求里的第三张图从头跟到尾。

1. 视觉网络入口，保存真正送上设备的图像块，核对红色通道和排列。
2. 投影完成后，保存 169 行内容向量，再检查补完边界后的 184 行。两份结果都带上图片标识和网格。
3. 语言模型入口，按实际记录的起点截出这 184 行。与第 2 步的整段逐行比较，另存对应的输入编号。
4. 生成时，保存逐步 token ID 和选择前的分数。找出第一次分歧，把两边共同的前缀留作重放输入。

若要评估模型能力，再加入相同权重、模板和解码条件的独立参考实现，覆盖三种颜色的六种排列，按位置分别计分。还可以用相同的第三张红图，分别要求「只报最后一种颜色」和「按顺序报出全部颜色」。这两道题考察的能力不同，结果要分开报告。

如果独立参考也反复错在相同位置，且中间张量、输入编号和候选排序都与参考一致，模型在这类问题上的表现就更值得关注。现有两条回答只能确认这次失败发生了，不能把原因归给某个框架或模型。

## 7. 在自己的电脑上复查

下载文末系列包并解压，在 `accuracy` 目录打开终端。下面的命令都在这个目录执行。第一步用 Python 3.10 或以上即可。

### 读取原始回答，核对请求顺序

```bash
python check_colors.py
```

[check_colors.py](accuracy/check_colors.py) 读取两份重建请求和六条记录。输出中每个服务名后面的三个数字依次是输入 token 数、输出 token 数、非空内容到达次数。

```text
rgb ba7885c5ba87 PNG bytes: 1284 1285 1285
  sg-default 577 6 5 red, green, blue
  sg         577 6 5 red, green, blue
  vl         577 6 5 red, green, blue
bgr 312d31d3f7ff PNG bytes: 1285 1285 1284
  sg-default 577 6 5 blue, green, green
  sg         577 6 5 blue, green, green
  vl         577 6 5 blue, green, blue
Pixels: both orders match the three solid RGB colors.
Injected error: cos=0.994565, image_row=34, grid=(2, 5), request_row=405
Toy scores: margin=0.50, max_error=0.03, winner=A
Toy scores: margin=0.04, max_error=0.03, winner=B
```

没有 Pillow 时会明确跳过像素检查，仍会核对请求、图片字节、错误行和两个候选分数的例子。想复查像素，可以在自己的 Python 环境安装 Pillow 后再运行一次。

### 运行固定源码的 CPU 检查

在已有 CPU 版 PyTorch、NumPy 和 Pillow 的环境中执行。第一次带 `--download`，会下载[清单](accuracy/sources.json)列出的四个 GitHub 源文件，核对文件摘要后，提取需要的函数。后续可以离线使用同一目录。

```bash
python cpu_stages.py sources --download
python cpu_stages.py sources
```

[CPU 检查脚本](accuracy/cpu_stages.py)直接向两边传入 PIL 图像，仅使用已经是 PIL 输入时的转换分支。它没有加载权重，也没有执行视觉网络、设备内核和语言模型。本次运行输出如下。

```text
blue: CPU paths agree; transposed patch rows = 0/1521
green: CPU paths agree; transposed patch rows = 0/1521
red: CPU paths agree; transposed patch rows = 0/1521
coordinate pattern: CPU paths agree; transposed patch rows = 1482/1521
183 splits: full image and retained suffix agree
Injected error: cos=0.994565, tail row=14, prompt row=405
```

### 对照自己采集的两份矩阵

只有 NumPy 也可以先运行 `python compare_rows.py --example`，它会在内存中复现第 4 节的单行错误。

换成真实数据时，先把同一张图、同一个阶段、同样布局的有效行取出来。若张量在不同卡上分片，要先按相同的全局位置还原。对 BF16 张量，按数值转成 FP32 后再保存，避免把底层的 16 位编码当作整数比较。下面的 `rows` 指已经对齐的二维浮点张量。

```python
import numpy as np

np.save("reference.npy", rows.detach().float().cpu().numpy())
```

另一份保存为 `candidate.npy`。在两个文件所在目录执行[逐行比较脚本](accuracy/compare_rows.py)。

```bash
python compare_rows.py reference.npy candidate.npy
```

脚本先检查形状、非数值（NaN）和无穷值。默认精确比较，适合第 4 节的复制检查。有明确的数值验收标准后，可用 `--atol` 和 `--rtol` 指定绝对、相对容差。单个分量的允许误差为 `atol + rtol × |参考值|`，一行内任何分量超出就记作失败。

对第 4 节的六维标记矩阵，脚本给出 `failed_rows=1`、`first_failed=34`、`max_abs=1.0`。`first_failed` 指第一个超出容差的行，`max_at` 指绝对差最大的元素坐标。两者可能出现在不同的行。带回源码核对时，先把行号换算到图片、分块和请求三个位置，再看它属于哪张图。

相关记录可对照[图像输入和专家路由](https://github.com/AkiYangDev/sglang/issues/53)、[BF16 舍入与算子精度](https://github.com/AkiYangDev/sglang/issues/56)、[两套框架的视觉路径](https://github.com/AkiYangDev/sglang/issues/63)。
