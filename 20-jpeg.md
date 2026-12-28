# 从 JPEG 到 NPU 的数据传输与预处理优化

一张 574 × 424 的猫图，磁盘上的 JPEG 文件只有 **34,676 字节**。把它放进一条图文请求，整个请求体是 **46,705 字节**。到了 Ascend 950DT 上，第一个缩放算子读到的图像却有 **730,128 个字节**。

三个数字分别来自文件、客户端和设备。要减少从 CPU 内存搬到 NPU 的数据量，先得认清图片经过这一步时长什么样。

![同一张猫图的文件、请求体和三种像素表示。原始 RGB 占 730128 字节，缩放后八位图块占 919632 字节，BF16 图块占 1839264 字节。](plates/jpg-bytes.png)

上图后三行是三种可以交给设备的输入。**小图要放大时，先传原始像素更省字节。大图要缩小时，先在 CPU 上把尺寸缩下来，往往更省。** 至于哪条路能让回答更快，还要把 JPEG 解码、缩放和设备等待一起算进去。

下面沿着 SGLang 的一次 DeepSeek V4.1 Flash 1214 图文请求，跟到视觉编码器的第一层投影。源码截图固定在[本次采集使用的提交](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a)。图片尺寸按宽 × 高写，张量形状遵循源码顺序，通常是高在前。

## 1. 服务端把 JPEG 还原成像素

### 请求体里的 46,705 字节

[这次测试的客户端](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L57-L93)从本地读 JPEG，用 Base64 把二进制数据写进一段文本，再把它和问题一起装进 JSON。这里用的是内嵌图片，若请求只发图片网址，下载会发生在另一处。

| 内容 | 字节数 |
| --- | ---: |
| JPEG 文件 | 34,676 |
| 文件转成 Base64 文本 | 46,236 |
| 图片前缀、提问、JSON 结构和生成参数等 | 469 |
| 发出的 JSON 请求体 | **46,705** |

Base64 每 3 个输入字节用 4 个字符表示，最后不足一组也要补齐。用 Python 算就是 `4 * ((34676 + 2) // 3)`。这里的字符都是 ASCII，每个占一个字节。请求体还没算 HTTP 请求头和网络协议开销。

我用原图和相同参数重新生成了整条请求，字节摘要与[采集时保存的记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-profile.jsonl)一致。服务端解开 Base64 后，手上仍然是那 34,676 字节的压缩文件。还要做一次 JPEG 解码，才有每个像素的颜色。

### 解码器先看颜色和方向

[SGLang · deepseek_v41.py 第 109–122 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/processors/deepseek_v41.py#L109-L122)

![deepseek_v41.py 红框标出第 110 至 114 行，设备缩放的配置条件](plates/code-21-deepseek_v41-109.png)

<details>
<summary>展开源码 · 设备缩放的配置条件</summary>

```python
self._npu = None
backend = get_mm().image_processor_backend
device_resize = (
    backend != "pil" and envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get()
)
is_npu = get_device().device == "npu"
extension = None
# NPU resize can fall back to Rust for large downscales.
if backend == "auto" and (is_npu or not device_resize):
    try:
        extension = load_rust_extension(
            "sglang.srt.rust_extensions._multimodal"
        )
        resize_patchify = extension.dsv41.resize_patchify
```

</details>

第 111–113 行决定是否允许把后续的**缩放**交给设备。配置名里有 `GPU`，这版 Ascend 实现也读取它。显式选择 `pil` 时，这个分支不会打开。选 `auto` 时，还会尝试加载扩展。

下面看这版实现为普通 RGB 照片提供的一条解码路径。它有[自己的启用条件](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L37-L62)，与缩放开关分开判断。

[SGLang · vision_preprocess.py 第 119–130 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L119-L130)

![vision_preprocess.py 红框标出第 122 至 126 行，检查 RGB 模式、透明信息与 JPEG 方向](plates/code-21-vision_preprocess-119.png)

<details>
<summary>展开源码 · 检查 RGB 模式、透明信息与 JPEG 方向</summary>

```python
try:
    # Keep Pillow's size checks. Leave color conversion, transparency,
    # animation and orientation changes to the shared image loader.
    with Image.open(BytesIO(data)) as image:
        if image.mode != "RGB" or "transparency" in image.info:
            return None
        if image.format == "JPEG":
            if image.getexif().get(ExifTags.Base.Orientation, 1) != 1:
                return None
        elif image.format == "PNG":
            if image.is_animated or _png_has_orientation_metadata(data):
                return None
```

</details>

第 122 行先读文件头。第 123 行检查图像模式和透明信息，第 126 行检查 JPEG 的 EXIF 方向。很多手机照片把旋转方向写在文件信息里，存储的像素顺序和相册里显示的方向可能不同。

这张猫图是 RGB，方向按 1 处理，无需旋转。需要额外处理的照片会从这里返回 `None`，由[上层交回通用加载器](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/processors/deepseek_v41.py#L169-L174)。如果为了加快解码跳过这一步，一张竖拍的照片可能会横着进入模型。

[SGLang · vision_preprocess.py 第 148–158 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L148-L158)

![vision_preprocess.py 红框标出第 156 至 158 行，检查三个通道并转为连续的 HWC 布局](plates/code-21-vision_preprocess-148.png)

<details>
<summary>展开源码 · 检查三个通道并转为连续的 HWC 布局</summary>

```python
try:
    from torchvision.io import decode_image

    encoded = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    pixels = decode_image(encoded)
except (ImportError, AttributeError, OSError, RuntimeError):
    # torchvision can be installed without its optional image codecs.
    return None
if pixels.dtype != torch.uint8 or pixels.shape[0] != 3:
    return None
return pixels.permute(1, 2, 0).contiguous().numpy()
```

</details>

第 151 行把 JPEG 字节看成一个一维数组。第 152 行才解码出像素。第 156–158 行检查结果，调整维度，并保证数据连续。

- 解码接口给出 `[3, 424, 574]`，三个颜色通道各放一整张平面，通常记作 CHW。
- 后续缩放接收 `[424, 574, 3]`，一个像素的红、绿、蓝三个数相邻，记作 HWC。
- 每个数是 `uint8`，范围为 0 到 255，占 1 字节。所以解码后的数据占 **424 × 574 × 3 = 730,128 字节**。

`permute` 改变查看各维的顺序。后面的 `contiguous()` 在原布局不满足要求时会把数据重新排好，可能发生一次 CPU 内存复制。排查 CPU 开销时，最好把解码和重排分开记。

设备记录能确认缩放输入的形状和数据类型。它看不到前一个工作进程究竟调用了哪个 JPEG 解码库。要确认解码器，需在图片处理器一端记录实际命中的分支。

## 2. 一列像素造成的差别

模型要求整张画布能切成边长 14 像素的小块。照片缩放后不一定刚好铺满画布。程序因此保存两对尺寸，一对给真实图像内容，另一对给最终画布。

[SGLang · deepseek_v41_image_processing.py 第 94–115 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L94-L115)

![deepseek_v41_image_processing.py 红框标出第 101 至 106 行，按面积放大，再对齐图块边长](plates/code-21-deepseek_v41_image_processing-94.png)

<details>
<summary>展开源码 · 按面积放大，再对齐图块边长</summary>

```python
def plan_image_grid(width: int, height: int, args):
    """Resize plan for an image of the given original size; a pure function of its arguments."""
    p = args.vision_patch_size
    if (
        args.vision_max_wh_ratio is not None
        and width > height * args.vision_max_wh_ratio
    ):
        width = height * args.vision_max_wh_ratio
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(
        height,
        width,
        best_height,
        best_width,
        p,
        args.vision_downsample_ratio,
        args.vision_max_n_token,
```

</details>

这组配置里，最小面积取 295,936 像素。猫图的面积是 574 × 424 = 243,376。按第 102–107 行的顺序手算一次。

1. 两边乘以同一个比例 `√(295936 ÷ 243376)`，约为 1.1027。
2. 宽度变成 632.95，高度变成 467.55。这里用 `int` 取整数部分，得到 632 × 467。
3. 两边分别向上对齐到 14 的倍数，画布变成 **644 × 476**。大图还会经过[图像位置数上限检查](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L75-L91)。

632 × 467 只是计算画布时用的中间数字。这里没有先把像素缩放一遍再放大一次。

[SGLang · deepseek_v41_image_processing.py 第 155–176 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L155-L176)

![deepseek_v41_image_processing.py 红框标出第 161 至 166 行，按原始宽高比计算实际内容尺寸](plates/code-21-deepseek_v41_image_processing-155.png)

<details>
<summary>展开源码 · 按原始宽高比计算实际内容尺寸</summary>

```python
def _plan_image_resize(image_width, image_height, args):
    lh, lw, height, width = plan_image_grid(image_width, image_height, args)
    stretch = (
        args.vision_max_wh_ratio is not None
        and image_width >= args.vision_max_wh_ratio * image_height
    )
    resize_h, resize_w = height, width
    if not stretch:
        if image_width / image_height > width / height:
            resize_h = max(1, round(image_height / image_width * width))
        elif image_width / image_height < width / height:
            resize_w = max(1, round(image_width / image_height * height))
    plan = {
        "height": height,
        "width": width,
        "resize_h": resize_h,
        "resize_w": resize_w,
        "top": round((height - resize_h) / 2),
        "left": round((width - resize_w) / 2),
        "patch_size": args.vision_patch_size,
    }
    return plan, lh, lw
```

</details>

第 163–166 行回到原图的宽高比，决定内容实际放多大。原图略宽，以画布宽度为准，高度是 `round(424 × 644 ÷ 574) = 476`。这一张正好铺满。

把原图宽度从 574 改成 573，高度保持 424。画布仍然是 644 × 476，但这次按高度计算内容宽度，得到 `round(573 × 476 ÷ 424) = 643`。

![两张原图宽度只差一个像素。最终画布相同，宽573的图右边多一列灰色，宽574的图正好铺满。](plates/jpg-edge.png)

第 173 行算左边留几列。`round((644 − 643) / 2)` 在 Python 中得到 0，唯一的空列留在右侧。灰边三个通道都填 127。

两张图都能切成 34 × 46 个小块，最后的张量形状完全相同。排查同一幅画面在两个实现里结果不一致时，值得先比一比**内容宽高、左上角偏移和最外一圈像素**。只比图块数量，这一列就漏掉了。

## 3. CPU 缩放和 NPU 缩放的传输量

把数据从主机内存送到设备内存，通常叫 H2D（Host to Device）。在这一步之前，处理器可以把照片保留为原始 RGB，也可以先把它整理成模型所需的图块。

### 三种输入的字节数

以猫图为例，原始 RGB 是 730,128 字节。缩放后的画布有 644 × 476 × 3 = 919,632 个颜色分量。每个分量用 `uint8` 表示，仍是 919,632 字节。提前转成 BF16（16 位浮点数），每个数占 2 字节，就变成 1,839,264 字节。

换成一张 2400 × 1700 的大图，用同一组尺寸规划参数，内容缩到 1540 × 1091，补边后的画布是 1540 × 1092。

| 仅算图像张量载荷 | 574 × 424 | 2400 × 1700 |
| --- | ---: | ---: |
| 原始 RGB | 730,128 B | 12,240,000 B |
| 先缩放，传 uint8 图块 | 919,632 B | 5,045,040 B |
| 先缩放，传 BF16 图块 | 1,839,264 B | 10,090,080 B |

![小图和大图分别以各自的 uint8 图块为一倍。小图的原始 RGB 为 0.79 倍，大图为 2.43 倍。](plates/jpg-compare.png)

对猫图，先传原始 RGB 比传八位图块少 189,504 字节，约 20.6%。对大图，先传原始 RGB 反而多出 7,194,960 字节，甚至超过已经转成 BF16 的图块。这是按形状算出的**图像载荷**，没有计入计划、索引表、内存对齐或中间复制。

算一张新图时，把原图面积除以画布面积，就能得到图中的蓝条长度。比值小于 1，原始 RGB 比八位图块占用更少。比值大于 2，原始 RGB 甚至比缩放后的 BF16 图块占用更多。

### 设备分支按每一边的缩小倍数判断

[SGLang · vision_preprocess.py 第 161–183 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L161-L183)

![vision_preprocess.py 红框标出第 167 至 172 行，按缩小比例决定是否交给设备](plates/code-21-vision_preprocess-161.png)

<details>
<summary>展开源码 · 按缩小比例决定是否交给设备</summary>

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

第 168–172 行比较原图和**实际内容**的宽、高。[这一版的上限是 2](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L19-L28)。只要任意一边的原始长度超过目标长度的两倍，就放弃这次设备缩放。刚好等于两倍还可以继续。

2400 × 1700 这张图，宽和高各缩小约 1.56 倍，都在范围内。两个方向乘起来，面积差已经超过两倍。它正好说明**设备路径允许处理的范围，比传输量最少的范围更宽**。这个判断还要限制缩小时滤波器需要读取的邻近像素数。

再试 4096 × 3072。按文末实验参数，目标内容为 1512 × 1134。光看宽度，4096 已经超过 1512 × 2，代码会返回 `None`。

[SGLang · vision_preprocess.py 第 81–87 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L81-L87)

![vision_preprocess.py 红框标出第 82 至 87 行，不满足设备缩放条件时交给 CPU](plates/code-21-vision_preprocess-81.png)

<details>
<summary>展开源码 · 不满足设备缩放条件时交给 CPU</summary>

```python
def patchify(self, image, config):
    if self.backend == "npu":
        prepared = prepare_image_npu(image, config)
        if prepared is not None:
            return prepared
    patches, h, w, lh, lw = self.cpu_patchify(image, config)
    return patches, None, h, w, lh, lw
```

</details>

第 86 行接着调用 CPU 路径。第 87 行的第二个返回值是 `None`，意思是图块已经准备好，设备不用再执行缩放计划。

CPU 输出的类型要看具体实现。[初始化代码](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L37-L57)中，显式选择 PIL 的八位路径、Rust 路径、设备缩放被拒绝后的普通 CPU 路径并不完全相同。下面这段是其中的 PIL 八位路径。

[SGLang · vision_preprocess.py 第 422–437 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L422-L437)

![vision_preprocess.py 红框标出第 429 至 436 行，在 CPU 上缩放补边并输出八位图块](plates/code-21-vision_preprocess-422.png)

<details>
<summary>展开源码 · 在 CPU 上缩放补边并输出八位图块</summary>

```python
def patchify_pil_bytes(image, config):
    """Keep CPU-resized patches in bytes until the worker uploads them."""
    from PIL import Image

    rgb = image if image.mode == "RGB" else to_rgb(image)
    plan, lh, lw = _plan_image_resize(*rgb.size, config)
    size = plan["resize_w"], plan["resize_h"]
    resized = rgb.resize(size, resample=Image.Resampling.BICUBIC)
    target = plan["width"], plan["height"]
    if size != target:
        padded = Image.new("RGB", target, (IMAGE_PAD_VALUE,) * 3)
        padded.paste(resized, (plan["left"], plan["top"]))
        resized = padded
    p = plan["patch_size"]
    patches = pack_rgb_patches(torch.from_numpy(np.array(resized)), p)
    return patches, resized.height // p, resized.width // p, lh, lw
```

</details>

第 429 行在 CPU 上完成双三次缩放，第 431–434 行按计划补边，第 436 行把图像切成小块。这里保留八位像素。[Rust 分支](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L400-L419)则把返回的位模式视为 BF16 图块。若还经过[预处理缓存打包](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/processors/deepseek_v41.py#L267-L279)，传递形式又可能改变。性能日志里同时记下 `shape`、`dtype` 和有没有缩放计划，比只记配置名更有用。

## 4. 从原始 RGB 到 1,564 行图块

### 跟着像素一起传递的缩放计划

[SGLang · deepseek_v41.py 第 227–241 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/processors/deepseek_v41.py#L227-L241)

![deepseek_v41.py 红框标出第 228 至 230 行，把缩放计划和网格写进元数据](plates/code-21-deepseek_v41-227.png)

<details>
<summary>展开源码 · 把缩放计划和网格写进元数据</summary>

```python
patches, plan, h, w, lh, lw = next(patchified)
metadata = {"n_vit_h": h, "n_vit_w": w}
if plan is not None:
    metadata[GPU_PLAN_KEY] = plan
count = len(image_token_types(lh, lw))
start = len(tokens)
tokens.extend([self.image_token_id] * count)
items.append(
    MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=patches,
        offsets=[(start, start + count - 1)],
        model_specific_data=metadata,
    )
)
```

</details>

第 227 行拿到的变量虽然叫 `patches`，里面有时还是完整的 RGB 图。第 229–230 行把缩放计划写进元数据，后面把图像数据放在 `feature` 里。这样模型端既能拿到像素，也知道该如何解释这些像素。

[SGLang · vision_inputs.py 第 44–53 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L44-L53)

![vision_inputs.py 红框标出第 46 至 52 行，在目标设备取得张量并按计划分支](plates/code-21-vision_inputs-44.png)

<details>
<summary>展开源码 · 在目标设备取得张量并按计划分支</summary>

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

第 46 行要求张量在模型所在的设备上。如果数据还在 CPU，这里涉及搬运。如果上游已经把它放到目标设备，就不能看见一次 `as_tensor` 就记一次上传。

第 49 行先找计划。有计划，接下来要完成缩放、补边、排图块和归一化。没有计划但类型为 `uint8`，走的是已排好图块的归一化分支。两者的元素类型相同，拿第二种数据再缩放一次就错了。

### 先横向计算，再纵向计算

[SGLang · vision_preprocess.py 第 346–361 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L346-L361)

![vision_preprocess.py 红框标出第 351 至 355 行，先缩放再检查是否需要补边](plates/code-21-vision_preprocess-346.png)

<details>
<summary>展开源码 · 先缩放再检查是否需要补边</summary>

```python
def materialize_image_npu(pixels: torch.Tensor, plan: dict) -> torch.Tensor:
    """Resize only when needed, then pad and pack the image in CHW patch order."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    arch22 = is_npu_arch22()
    height, width = plan["resize_h"], plan["resize_w"]
    if pixels.shape[:2] != (height, width):
        pixels = _resize_image(pixels, height, width, arch22)
    if (height, width) != (plan["height"], plan["width"]):
        pixels = _pad_image(pixels, plan, arch22)
    # Normalization is pointwise. On 910C the HWC-to-CHW transpose is
    # faster on BF16, even though the elements are twice as wide.
    patch_size = plan["patch_size"]
    if arch22:
        return pack_rgb_patches(normalize_patches(pixels), patch_size)
    return normalize_patches(pack_rgb_patches(pixels, patch_size))
```

</details>

猫图在第 353 行需要缩放，尺寸刚好铺满，所以跳过第 355 行补边。实际设备记录中，前后两个阶段的形状如下。

```text
输入 RGB       [424, 574, 3]
横向结束       [424, 644, 3]
纵向结束       [476, 644, 3]
```

把 574 列变成 644 列时，很多新像素的位置都落在原图两列之间。双三次插值会从附近取几个像素，给每个像素一个权重，再把它们的贡献加起来。**同样的输入宽度和目标宽度，每一列要读哪些位置、各占多少权重，都可以提前算好。**

[SGLang · vision_preprocess.py 第 220–243 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L220-L243)

![vision_preprocess.py 红框标出第 234 至 240 行，一次上传两轴滤波表，再拆成视图](plates/code-21-vision_preprocess-220.png)

<details>
<summary>展开源码 · 一次上传两轴滤波表，再拆成视图</summary>

```python
@lru_cache(maxsize=_RESIZE_FILTER_CACHE_SIZE)
def _resize_filters(
    horizontal, vertical, device, _stream_id, *, horizontal_dim=1, packed=False
):
    """Upload both axes together and reuse their views on the producing stream."""
    # Each distinct resize needs one pair of [taps, output size] tables.
    # Skip unchanged axes and share a single pair for identical scales and sizes.
    tables = {}
    for axis in (horizontal, vertical):
        if axis[0] != axis[1] and axis not in tables:
            tables[axis] = _bicubic_coefficients(*axis)

    if not tables:
        return None, None

    flat = np.concatenate(list(tables.values()), axis=None)
    flat = torch.from_numpy(flat).to(device)
    parts = flat.split([table.size for table in tables.values()])
    filters = {
        axis: part.view(table.shape).unbind(0)
        for (axis, table), part in zip(tables.items(), parts)
    }

    if packed:
```

</details>

第 228–230 行为发生变化的轴生成索引和权重。若横向、纵向对应的原始长度和目标长度完全一样，两边共用一份表。第 235–240 行把表拼起来上传，然后在设备上按原形状拆出各自的视图。

函数外面的 `lru_cache` 会保留最近使用的结果。设备、执行流、原始尺寸和目标尺寸等参数共同参与复用。换了一张内容不同的照片，只要这些条件一样，滤波表仍然有用。表里保存的是采样位置和权重，没有上一张照片的颜色。

[SGLang · vision_preprocess.py 第 271–282 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L271-L282)

![vision_preprocess.py 红框标出第 276 至 281 行，逐组取邻近像素，加权后累加](plates/code-21-vision_preprocess-271.png)

<details>
<summary>展开源码 · 逐组取邻近像素，加权后累加</summary>

```python
def _resize_axis(pixels, dim, filters, arch22):
    if filters is None:
        return pixels
    # Accumulate one tap at a time instead of expanding the full RGB image
    # by the filter width. Round and saturate before the next pass.
    remaining = iter(filters)
    index, weight = next(remaining)
    acc = pixels.index_select(dim, index) * weight
    for index, weight in remaining:
        acc.addcmul_(pixels.index_select(dim, index), weight)
    return _round_pixels(acc, arch22)
```

</details>

第 278 行先取一组邻近像素，乘上权重。第 279–280 行每轮再取一组，乘完累加到已有结果里。这样不必一次把所有邻近像素铺成一份更大的张量。

第 281 行会在这一轮结束时[舍入、限制到 0–255 并转回八位](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L259-L268)，再进入下一个方向。若改为横向保留小数、纵向算完再统一舍入，中间值就变了。检查融合实现时，需要单独看这个边界。

### 一块里面先排红，再排绿和蓝

[SGLang · vision_preprocess.py 第 382–390 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L382-L390)

![vision_preprocess.py 红框标出第 386 至 389 行，把同一块的像素按通道排好](plates/code-21-vision_preprocess-382.png)

<details>
<summary>展开源码 · 把同一块的像素按通道排好</summary>

```python
def pack_rgb_patches(pixels: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Pack an HWC image in row-major patch order, with CHW within each patch."""
    height, width, channels = pixels.shape
    p = patch_size
    return (
        pixels.reshape(height // p, p, width // p, p, channels)
        .permute(0, 2, 4, 1, 3)
        .reshape(-1, channels, p, p)
    )
```

</details>

以 14 × 14 的图块为例，第 387 行把画布的高拆成“34 排图块、每块 14 行”，宽拆成“46 列图块、每块 14 列”。第 388 行调换维度，第 389 行按图块展开。

```text
画布        [476, 644, 3]
拆开高宽    [34, 14, 46, 14, 3]
调整顺序    [34, 46, 3, 14, 14]
每块一行    [1564, 3, 14, 14]
投影输入    [1564, 588]
```

![把4行4列的像素切成四个2×2的小块。左上角的图块依次读取0、1、4、5号像素，在每个通道内按同样的顺序排列。](plates/jpg-layout.png)

图中把小块缩成了 2 × 2。第一个小块里有 0、1、4、5 号像素。直接把原数组每四个像素切一段，第一段会变成 0、1、2、3，已经跨到了右边的小块。即使元素个数完全正确，模型看到的局部图像也乱了。

这张猫图有 1,564 块，每块 3 × 14 × 14 = 588 个数。`1564 × 588` 正好还是 919,632。排布改变了，同一种元素类型下的数据量没变。为了把这些值放到新的相邻地址上，设备仍然可能真的搬一次数据。下一节的任务 259 就记录了这次转置。

### 灰色填充值的舍入

[SGLang · vision_preprocess.py 第 393–397 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L393-L397)

![vision_preprocess.py 红框标出第 397 至 397 行，先居中再缩放，最后转 BF16](plates/code-21-vision_preprocess-393.png)

<details>
<summary>展开源码 · 先居中再缩放，最后转 BF16</summary>

```python
def normalize_patches(patches: torch.Tensor) -> torch.Tensor:
    """Map byte pixels to [-1, 1] in FP32 before rounding to BF16."""
    # Center first. Dividing before subtracting one loses enough precision
    # on Ascend to round the gray padding byte (127) to a different BF16 value.
    return patches.float().sub_(_PIXEL_MIDPOINT).div_(_PIXEL_MIDPOINT).bfloat16()
```

</details>

红框里的 `_PIXEL_MIDPOINT` 是 127.5。先转成 32 位浮点数（FP32），减去 127.5，再除以 127.5，最后转 BF16。像素 0 对应 −1，255 对应 1，灰边用的 127 对应 −1/255，接近零但仍是负数。

同一个数学式子，改变运算顺序后中间结果的精度可能不同。一个很便宜的检查是把 0–255 全部跑一遍，比较转成 BF16 后的逐项结果。再拿带灰边的图片检查整张图，可以把归一化问题和补边位置问题分开。

上面跟的是 950DT。对照[另一条设备分支](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L316-L343)，Ascend 910C 在横向缩放时会考虑先转置，使每次读取能沿连续的行进行。第 359–360 行也会先归一化、再排图块。两台设备即使输出相同，时间线上的算子顺序仍可能不同。

## 5. 用实际采集核对数据搬运和缩放

[原始 Profiler 数据库与时间线](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)　·　[本文使用的 42 条事件](jpeg/events.csv)

这次在八卡 Ascend 950DT 上并发发送 8 条单图请求。这里只看第 0 个工作进程（rank 0）中的一条。下图从原始数据库按时间戳重画，零点放在第一个横向取数任务开始的时刻。上半图的三条长条都在 CPU 上，下面放大的是 NPU 上的设备任务。

![上图为 CPU 侧嵌套的 aten::to、aten::copy_ 和 aclrtMemcpy，下图放大 NPU 流57上的37项预处理任务。](plates/jpg-time.png)

### 三个拷贝相关的时间不能相加

在 MindStudio Insight 里打开解压后的采集，进入 Timeline。先找到 `step[EXTEND bs=1 toks=228]`，再在视觉计算前找到输入带有 `424,574,3` 的 `GatherV2`。从这里向左看一毫秒左右（1 毫秒等于 1,000 微秒，记作 1,000 µs），展开 PyTorch 和 CANN 轨道。

| 同一 CPU 线程 | 起止时间，µs | 耗时，µs |
| --- | ---: | ---: |
| `aten::to` | −861.781 至 −110.311 | 751.470 |
| `aten::copy_` | −853.151 至 −111.291 | 741.860 |
| `aclrtMemcpy` | −837.321 至 −113.221 | 724.100 |

在调用 `aclrtMemcpy` 的这段时间里，外面的 `aten::copy_` 和 `aten::to` 也都还没有返回。若把三行相加，同一段时间就数了三次。这里另有一次 11.260 µs 的流同步，也在外层调用之内。

**724.100 µs 是主机侧拷贝接口从进入到返回的时间。** 这份记录没有给出这次调用独立的实际传输字节数和纯搬运起止时间。我们能从后续算子的输入确认原始 RGB 有 730,128 字节，但不能直接拿这个数除以 724.100 µs 当作链路带宽。

### 37 个设备任务和中间的间隔

沿着设备流 57 往右读。任务号采用本份数据库里的 `globalTaskId`，换一次采集时优先按形状找。

| 设备任务 | 能核对的变化 |
| --- | --- |
| 227–242 | 从 574 列变成 644 列，输出是八位像素 |
| 243–258 | 从 424 行变成 476 行，输出仍是八位像素 |
| 259 | 五维转置，输出 `[34,46,3,14,14]` |
| 260–263 | 八位转 FP32、减、乘、转 BF16 |
| 264 | 第一次图块投影，`[1564,588]` 变成 `[1564,1024]` |

第 262 项在设备表里显示为 `Muls`。源码里写的是除以固定值，设备实现可以用乘倒数完成。沿着前后的形状和类型来找，比只搜 Python 函数名更容易对上。

把 227 到 263 的各项时长加起来，得到 **188.454 µs**。从 227 开始到 263 结束，实际跨过了 **636.315 µs**。相差的 **447.861 µs** 分散在这些任务之间。

| 阶段 | 任务累计，µs | 首尾跨度，µs |
| --- | ---: | ---: |
| 横向缩放 | 92.444 | 273.764 |
| 纵向缩放 | 67.760 | 214.871 |
| 排图块 | 9.041 | 9.041 |
| 归一化及类型转换 | 19.209 | 63.061 |

分段的首尾跨度没有包括段与段之间的间隔。图中的白色只能说明这些任务没覆盖那段时间。继续定位时，还得看 CPU 有没有及时把下一项放进队列、其他流有没有工作、有没有必须等待的数据。

如果要从这份记录选一个优化实验，我会先圈住两轮缩放。这里有 32 个任务，反复取数、转类型和累加。可以先试着把**一个方向内**的取数与加权合到一起，保留横向结束时的八位舍入。对照同一份 RGB，一边检查像素，一边看 227–258 的首尾跨度能否缩短。447.861 µs 是观察到的间隔总量，不能预先计作收益。

## 6. 大图和小图的实际耗时

前面拆的是一条开着 Profiler 的服务请求。为了看平常处理一张图要花多久，下面用了**另一组没有开启采集的单卡记录**。我按文件摘要核对了两轮使用的 JPEG，猫图也与前面的采集一致。

[计时脚本](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/benchmark.py#L282-L304)在三个地方读时钟。起点是内存里的 JPEG 字节，中间是图片处理器返回，终点是图像向量生成并完成设备同步。

| 输入 | 处理器返回前 | 返回后至同步 | 全段 |
| --- | ---: | ---: | ---: |
| 574 × 424 | 1.260 | 9.880 | **11.159** |
| 2400 × 1700 | 10.814 | 78.011 | **88.795** |

单位为 ms。每张图两轮，每轮先预热 8 次，再测 20 次。每列分别对合并后的 40 个样本取中位数，所以左右两段的中位数相加与整段中位数会略有差异。

第一段包括图片加载、解码、准备输入等工作。这里把部分预处理放在设备端，所以处理器返回后还会发生搬运、缩放、图块整理，以及整个视觉编码器和对齐模块的计算。表中的 78.011 ms 不能归给上传，也不能拿第 5 节的单次采集时长从这里直接扣减。

这两行是不同输入的耗时。要判断缩放放在 CPU 还是 NPU 更快，需要给**同一张图**换路径做对照。具体可以分两轮。

1. **从同一份已解码 RGB 开始。** 固定目标画布和图块顺序，比较 CPU 缩放后上传八位图块、上传原始 RGB 后再缩放。两边都到 BF16 图块准备完成并同步时停表。记录形状、类型、有效载荷、CPU 时间和设备任务跨度，单独保留第一次建立滤波表的耗时。
2. **再从 JPEG 字节开始。** 恢复解码、缓存和进程间交接，测到完整图像向量。然后用相同图片顺序、输出长度、请求数和并发跑整模，检查首个 token 延迟及长尾。若第一轮节省了时间，第二轮却变慢，回到解码线程、队列和缓存命中记录定位。

精度检查也可以分段。先比解码后的 RGB，再比缩放结果和补边，接着比较八位图块及 BF16 输入，最后比较图像向量。如果第一处差异已经在 JPEG 解码后出现，先让两个缩放实现读取同一份 RGB，再比较它们的输出。

## 7. 复算时间线和像素差异

### 从原始采集复算

[时间线事件表](jpeg/events.csv)　·　[80 次单卡计时](jpeg/latency.csv)　·　[复算脚本](jpeg/measure.py)

把三个文件放在同一个目录，运行下面的命令。只用 Python 标准库，无需模型或 NPU。

```bash
python3 measure.py
```

要核对原始设备记录，再下载 [sg-r0.zip](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)，保留压缩包，运行下面的命令。

```bash
python3 measure.py --verify sg-r0.zip
```

脚本提取数据库，以只读方式查询任务、输入输出形状、数值类型和主机事件。看到 `DB matches events.csv`，表示 38 个设备任务和 4 条主机事件都与明细一致。38 个设备任务里含有第一次投影，它只用来标记终点之后的下一步，未计入预处理的 37 项。

<details>
<summary>复算输出和两次实验的配置</summary>

```text
CPU API                      begin      end   elapsed (us)
aten::to                  -861.781 -110.311  751.470
aten::copy_               -853.151 -111.291  741.860
aclrtSynchronizeStream    -849.931 -838.671   11.260
aclrtMemcpy               -837.321 -113.221  724.100
NPU tasks                task sum     span    gaps (us)
227-242                    92.444  273.764 181.320
243-258                    67.760  214.871 147.111
259-259                     9.041    9.041   0.000
260-263                    19.209   63.061  43.852
227-263                   188.454  636.315 447.861
projection starts at 799.079 us
Standalone P50 (ms)   prepare   encode+sync   total
574x424                1.260       9.880    11.159
2400x1700             10.814      78.011    88.795
```

- 第 5 节来自[八卡服务的启动配置](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/launch-sg.sh)，Ascend 950DT、CANN 9.3.0.P036 B226、SGLang `98dcd6e`，使用注意力 DP8、TP1。设备图像预处理和视觉融合打开，视觉图回放关闭。预热后同时发出 8 条相同的请求，各生成 2 个 token。文中只分析 rank 0。主机与设备事件使用同一份数据库的时间基准。
- 第 6 节是[单卡实验](https://github.com/AkiYangDev/sglang/tree/3e26bd81054323236e6b6e338527e3a35709b0bb)，Ascend 950DT、CANN 9.3.0.P250 B221、SGLang `65a74c4`，TP1，逐条执行，开启视觉融合与设备图像预处理，关闭视觉图回放和预处理缓存。原记录见[第一轮](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/sg97.json)和[第二轮](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/sg97rep.json)的 `single`、`large`。随文 CSV 按纳秒保存计时，`--verify` 核对的是第 5 节的事件表。
- 原始照片未再次分发。猫图的 SHA-256 为 `400dba035cfeaf5a2b172e63b1fd7f3e65c7f7e84d8b18b6dca312d9814d0bd4`。两组都是已有设备记录的复算，本次没有重新进行 NPU 对照测速。

</details>

### 在 CPU 上检查一列灰边

下载 [check_pixels.py](jpeg/check_pixels.py)、[图像尺寸规划源码](https://raw.githubusercontent.com/sgl-project/sglang/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py) 和 [Ascend 预处理源码](https://raw.githubusercontent.com/sgl-project/sglang/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py)，保持原文件名，放在同一目录。使用装有 PyTorch、NumPy 和 Pillow 的 Python 环境即可，CPU 版 PyTorch 就能运行。本文使用 Python 3.12、PyTorch 2.15.0+cpu、NumPy 2.5.4、Pillow 12.3.0。

```bash
python3 check_pixels.py
```

脚本会先核对两份源码的版本。默认使用固定种子生成的 RGB 像素，最小面积 295,936，图块边长 14，下采样比例 3，图像位置预算 1,024，不额外限制宽高比。要试自己的照片，可以执行 `python3 check_pixels.py --jpeg photo.jpg`，选择方向正常的 RGB JPEG。

```text
256 gray levels: CPU BF16 match
574x424 -> 644x476 on 644x476 RGB=730128 U8=919632 BF16=1839264
  elements=919632 byte_diff=0 bf16_diff=0
573x424 -> 643x476 on 644x476 RGB=728856 U8=919632 BF16=1839264
  elements=919632 byte_diff=0 bf16_diff=0
2400x1700 -> 1540x1091 on 1540x1092 RGB=12240000 U8=5045040 BF16=10090080
  elements=5045040 byte_diff=0 bf16_diff=0
4096x3072 -> 1512x1134 on 1512x1134 RGB=37748736 U8=5143824 BF16=10287648
  CPU fallback: skipped device resize math
```

第一行检查了 256 个灰阶。接下来的 `byte_diff` 是与 Pillow 参考路径相比，排列好的八位图块中有多少个元素不同。`bf16_diff` 是归一化后与参考实现相比，有多少个 BF16 元素不同。三组可走设备缩放的输入都为 0。用原始猫图通过 Pillow 解码后再做同一组对照，919,632 个分量也全部一致。

4096 × 3072 那一项触发 CPU 回退，所以没有打印两项差异计数。这里在 CPU 上复用了源码中的滤波、舍入、补边和打包函数，只验证这条计算路径的数值。真正合入设备优化前，仍要在目标 NPU 上复核实际算子和视觉向量。

如果只留一组边界回归，我会把 573 × 424 和 574 × 424 放在一起。前者必须在最右侧留一列灰边，后者必须铺满。两张图的张量都能顺利通过形状检查，只有把像素也拿出来比较，才能发现那一列有没有被错误地补上或丢掉。
