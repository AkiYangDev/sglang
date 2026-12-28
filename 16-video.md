# SGLang 的视频抽帧与时间定位

一段 5 秒的视频，每秒 24 帧。指示灯只在第 55、56、57 帧亮起，持续 125 毫秒。用户想知道灯亮过没有，亮的时候在第几秒。

实验用程序按帧号生成测试画面。把目标抽帧率设为每秒 2 帧，传给后续处理的画面里，灯一次也没亮。改成每秒 4 帧，抽到了第 56 帧。它在原片中的时刻约为 **2.33 秒**，写进模型提示词里的时间却是 **2.2 秒**。

![指示灯亮起前后的帧号，两次抽样只有第二次落入亮灯区间](plates/lab-lamp.png)

帧号从 0 开始。橙色带覆盖亮灯的三帧，方点是实际抽中的画面。上排的相邻两点是 52 和 66，整段亮灯都落在间隔里。下排的第 56 帧落在橙色带里。

现在把灯提前三帧点亮，持续时间保持 125 毫秒。上排恰好能看到亮灯的第 52 帧，下排却在 50 和 56 之间跳了过去。两次实验只改变了灯亮的时刻。

| 灯亮的原始帧号 | 每秒抽 2 帧 | 每秒抽 4 帧 |
| --- | --- | --- |
| 55、56、57 | 没抽到 | 抽到 56 |
| 52、53、54 | 抽到 52 | 没抽到 |

关键在于增加抽帧数时，这条路径会重新排整条时间轴上的取样点。**原来选中的画面，下一轮可能不再入选。** 下文沿着第一组的第 56 帧看它在提示词中的位置。

## 1. 从目标帧率算到实际帧号

下面跟着 SGLang 的 Qwen3-VL 分离式视觉编码路径读。视觉服务先读视频，语言模型一侧拿到特征和时间信息，再重建提示词。这里有两个容易叫混的帧率。

| 名称 | 本例取值 | 用途 |
| --- | --- | --- |
| 原片帧率 `video_fps` | 每秒 24 帧 | 把原始帧号换算成秒 |
| 目标抽帧率 `fps` | 每秒 2 或 4 帧 | 估算要保留多少帧 |

<details>
<summary>视觉服务源码 · 确认样本由哪一层选出</summary>

[SGLang · preprocessor.py 第 549–562 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/preprocessor.py#L549-L562)

![preprocessor.py 红框标出第 553 至 559 行，已经抽过帧，关闭后续的重复抽样](plates/code-17-preprocessor-549.png)

<details>
<summary>展开源码 · 已经抽过帧，关闭后续的重复抽样</summary>

```python
try:
    video_processor_kwargs = {}
    if "qwen" in self.model_type:
        video_processed = [
            await preprocess_video(
                video, video_config=self.vision_config.get("video", {})
            )
            for video in video_items
        ]
        videos, video_metadata = map(list, zip(*video_processed))
        video_processor_kwargs["do_sample_frames"] = False
        if video_metadata:
            video_processor_kwargs["video_metadata"] = video_metadata
        return videos, video_processor_kwargs
```

</details>

对这里的 Qwen 分支，服务先调用 [`preprocess_video`](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L225-L236)，随后把 `do_sample_frames` 设为 `False`。此时给下游的意思是已经选过帧，继续处理这些画面即可。若只在后面的处理器上看到这个开关，很容易误以为服务读入了全部 120 帧。

</details>

[SGLang · qwen_vl_media_processing.py 第 138–160 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L138-L160)

![qwen_vl_media_processing.py 红框标出第 149 至 155 行，以时长和目标帧率求帧数，再按上下限调整](plates/code-17-qwen_vl_media_processing-138.png)

<details>
<summary>展开源码 · 以时长和目标帧率求帧数，再按上下限调整</summary>

```python
assert not ("fps" in ele and "nframes" in ele), (
    "Only accept either `fps` or `nframes`"
)
if "nframes" in ele:
    nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
else:
    fps = ele.get("fps", FPS)
    min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
    max_frames = floor_by_factor(
        ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR
    )
    nframes = total_frames / video_fps * fps
    if nframes > total_frames:
        logger.warning(
            f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]"
        )
    nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
    nframes = floor_by_factor(nframes, FRAME_FACTOR)
if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
    raise ValueError(
        f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}."
    )
return nframes
```

</details>

红框第 149 行先算时长。`120 ÷ 24 = 5` 秒，乘以目标帧率 2，得到 10 帧。再受最低帧数、最高帧数和原视频总帧数约束，最后向下对齐到 2 的倍数。

最低帧数会改变短片的结果。脚本还试了一段只有 24 帧的 1 秒素材。目标是每秒 2 帧，按时长本来只需 2 帧，这个版本的[默认下限是 4 帧](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L40-L43)，实际返回 4。直接指定 `nframes` 则走第 141 行的另一条分支，按倍数取整。两种参数不能同时给。

[SGLang · qwen_vl_media_processing.py 第 261–273 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L261-L273)

![qwen_vl_media_processing.py 红框标出第 266 至 269 行，在首尾帧之间均匀取整数帧号](plates/code-17-qwen_vl_media_processing-261.png)

<details>
<summary>展开源码 · 在首尾帧之间均匀取整数帧号</summary>

```python
total_frames, video_fps = len(vr), vr.avg_fps

nframes = smart_nframes(
    video_config, total_frames=total_frames, video_fps=video_fps
)
idx = np.linspace(0, total_frames - 1, num=nframes, dtype=np.int64)
idx = np.unique(idx)

video = _decode_frames(vr, idx.tolist(), retry_on_cpu_after_gpu_oom)

video = video.permute(0, 3, 1, 2)  # NHWC -> TCHW

nframes, _, height, width = video.shape
```

</details>

第 266 行决定具体看哪些画面。第一次共取 10 帧，起点是 0，终点是 119。两端都要取，中间就有 9 个间隔，每个约为 `119 ÷ 9 = 13.22` 帧。对本例这些非负数，生成整数时向下取整。

```text
序号       0   1   2   3   4   5   6   7    8    9
原片帧号   0  13  26  39  52  66  79  92  105  119
```

如果按每 12 帧固定取一帧，得到的会是 0、12、24，最后停在 108。拿这一串帧号到播放器里检查，就会和服务实际看到的内容错开。排查单个事件时，最值得保存的是[真正回传的 `frames_indices`](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L314-L320)。

<details>
<summary>同一文件的另一种取整方式</summary>

[SGLang · qwen_vl_media_processing.py 第 388–397 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L388-L397)

![qwen_vl_media_processing.py 红框标出第 392 至 394 行，另一条抽帧路径先插值再四舍五入](plates/code-17-qwen_vl_media_processing-388.png)

<details>
<summary>展开源码 · 另一条抽帧路径先插值再四舍五入</summary>

```python
total_frames, video_fps = len(vr), vr.avg_fps
nframes = smart_nframes(
    video_config, total_frames=total_frames, video_fps=video_fps
)
indices = torch.linspace(0, total_frames - 1, nframes).round().long().tolist()

video = _decode_frames(vr, indices, retry_on_cpu_after_gpu_oom).permute(0, 3, 1, 2)

nframes, _, height, width = video.shape
factor_area = image_factor * image_factor
```

</details>

另一个函数 `sample_qwen3_vl_video` 采用 `torch.linspace(...).round()`。例如第 4 个样本的实数位置约为 39.67，这里会选 40，本文的 NumPy 路径选 39。两边帧数相同，在画面突变处却可能看到不同内容。对比两个服务之前，先比帧号，再比图像处理和模型输出。

</details>

## 2. 第 56 帧和它的时间标签

回到指示灯在第 55 至 57 帧亮起的原始视频。目标是每秒 4 帧，5 秒共取 20 帧。顺着抽样列表从头数，第 9 和第 10 个样本分别是原片帧号 50 和 56。前一个样本灯灭，后一个样本灯亮。

[SGLang · preprocessor.py 第 793–808 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/preprocessor.py#L793-L808)

![preprocessor.py 红框标出第 801 至 807 行，使用原始帧率和抽中的帧号](plates/code-17-preprocessor-793.png)

<details>
<summary>展开源码 · 使用原始帧率和抽中的帧号</summary>

```python
video_metadata = video_processor_kwargs["video_metadata"]
try:
    merge_size = (
        self.model_config.hf_config.vision_config.spatial_merge_size
    )
except (AttributeError, KeyError):
    merge_size = 2
video_timestamps = []
for metadata in video_metadata:
    video_fps = metadata.get("fps", None) or 24
    frames_indices = metadata.get("frames_indices", None)
    timestamps = self._calculate_timestamps(
        frames_indices, video_fps, merge_size
    )
    video_timestamps.append(timestamps)
processor_input["video_timestamps"] = video_timestamps
```

</details>

第 802 行读的是原视频帧率，第 803 行取出刚才选中的原始帧号。必须配套使用。把第 56 帧除以抽帧率 4 会得到 14 秒，已经跑到片尾之外了。

还需要确认一组放几帧。这个版本在第 795 行从 `spatial_merge_size` 取分组参数，缺少字段时取 2。[本文所用的模型配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json)里，空间合并因子和时间方向的 `temporal_patch_size` 恰好都是 2。一个描述空间小块怎样合并，一个描述时间上几帧为一组。换模型时要分别核对，尤其要检查最终时间标签数和视觉网格的时间维能否对齐。

[SGLang · preprocessor.py 第 977–989 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/preprocessor.py#L977-L989)

![preprocessor.py 红框标出第 984 至 988 行，按每组首尾时刻的平均值标注时间](plates/code-17-preprocessor-977.png)

<details>
<summary>展开源码 · 按每组首尾时刻的平均值标注时间</summary>

```python
def _calculate_timestamps(self, indices, video_fps: float, merge_size: int = 2):
    if not isinstance(indices, list):
        indices = indices.tolist()
    if len(indices) % merge_size != 0:
        indices.extend(
            indices[-1] for _ in range(merge_size - len(indices) % merge_size)
        )
    timestamps = [idx / video_fps for idx in indices]
    timestamps = [
        (timestamps[i] + timestamps[i + merge_size - 1]) / 2
        for i in range(0, len(timestamps), merge_size)
    ]
    return timestamps
```

</details>

第 984 行把每个帧号除以原片帧率。红框下面的循环每次取这一组的首尾时间求平均。组内有两个样本，这次就取 50 和 56。

![第 50 和 56 帧分别位于 2.083 和 2.333 秒，组中点为 2.208 秒](plates/lab-time.png)

两帧的中点是 `(50 + 56) ÷ 2 ÷ 24 ≈ 2.2083` 秒。对应原片第 53 帧。**第 53 帧没有被抽到，那一刻灯也还没亮。** 这个时间用来标记整组画面，无法精确代表亮灯的那一刻。

第 980 行还有一个处理尾部的细节。传进来的帧号凑不满一组时，这个时间计算函数重复最后一个编号。本文的 10 帧和 20 帧都能成对分组，没有用到这个分支。

## 3. 写进提示词的时间和画面

[SGLang · qwen_vl.py 第 449–466 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L449-L466)

![qwen_vl.py 红框标出第 461 至 466 行，时间文字按一位小数写入输入](plates/code-17-qwen_vl-449.png)

<details>
<summary>展开源码 · 时间文字按一位小数写入输入</summary>

```python
elif modality == Modality.VIDEO:
    curr_timestamps = video_timestamps[video_idx]
    num_frames = video_grid_thw[video_idx][0]
    frame_seqlen = video_grid_thw[video_idx][1:].prod().item() // (
        spatial_merge_size**2
    )
    video_tokens = []
    _current_offset = len(input_ids) + mm_start_idx + 1 - cur_idx
    # take single frame as one mm_item
    for frame_idx in range(num_frames):
        if frame_idx > 0:
            modality_list.append(Modality.VIDEO)
        curr_time = curr_timestamps[frame_idx]
        timestamp_text = f"<{curr_time:.1f} seconds>"
        timestamp_tokens = self._processor.tokenizer.encode(
            timestamp_text, add_special_tokens=False
        )
        video_tokens.extend(timestamp_tokens)
```

</details>

第 451 行的 `num_frames` 取自 `video_grid_thw` 的第一维。在这个例子里，20 个抽样帧组成 10 组，循环执行 10 次。红框里的 `:.1f` 把组中点写成一位小数，得到 `<2.2 seconds>`。随后分词器把这串文字编码成语言模型能读的编号。这里用的是 Qwen3-VL-8B-Instruct 的实际分词器。

[SGLang · qwen_vl.py 第 467–481 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L467-L481)

![qwen_vl.py 红框标出第 471 至 476 行，视频特征的起止下标排除边界标记](plates/code-17-qwen_vl-467.png)

<details>
<summary>展开源码 · 视频特征的起止下标排除边界标记</summary>

```python
_current_offset += len(timestamp_tokens)
if vision_start_token_id is not None:
    video_tokens.append(vision_start_token_id)
    _current_offset += 1
video_tokens.extend([video_token_id] * frame_seqlen)
if vision_end_token_id is not None:
    video_tokens.append(vision_end_token_id)
offsets.append(
    (_current_offset, _current_offset + frame_seqlen - 1)
)
_current_offset += (
    frame_seqlen + 1
    if vision_end_token_id is not None
    else frame_seqlen
)  # for vision_end_token_id
```

</details>

时间文字后面是开始标记、这一组画面的视觉位置、结束标记。第 475 行只登记中间视觉位置的起止下标。这样，时间文字保留自己的文字含义，视觉向量也不会覆盖时间文字。

用一组 448 × 448 的帧手算一次。每边按 16 像素切块得到 28 个小块，再把空间上 2 × 2 个小块合成一个位置。于是每组占 `14 × 14 = 196` 个视觉位置。脚本把模型的网格输入设为 `[10, 28, 28]`，和前面十组帧对应。

本例所有时间文字各占 6 个 token，一组总长为 `6 + 1 + 196 + 1 = 204`。不同分词器或更长的时间字符串要重新数。为方便核对，原始提示词只放五个编号，依次是一个文字编号、外层开始标记、视频占位符、外层结束标记、一个文字编号。

| 位置用途 | 抽 10 帧 | 抽 20 帧 |
| --- | ---: | ---: |
| 画面 | 980 | 1,960 |
| 时间文字 | 30 | 60 |
| 每组的起止标记 | 10 | 20 |
| 保留的外层标记和文字 | 4 | 4 |
| 总长度 | **1,024** | **2,044** |

含亮灯画面的是第五组。它前面已经有两个外层位置和四个完整组。跳过本组的 6 个时间编号和开始标记，第一行视觉特征的下标是 `2 + 4 × 204 + 6 + 1 = 825`。最后一行是 `825 + 196 − 1 = 1020`。这就是日志里的 `span (825, 1020)`。

[位置编码处理视频网格时](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/mrope_rope_index.py#L119-L126)，这条路径还会把一段包含多个时间组的网格展开成多条记录。模型输入里的秒数可以直接在提示词里找到。查时间标签时，只打印位置编码里的时间轴会漏掉这部分文字。

## 4. 抽帧密度和每帧清晰度

识别一闪而过的灯，抽帧间隔很重要。读取灯旁边的一行小字，画面缩放后还剩多少像素也很重要。两件事会争用同一份输入预算。

[SGLang · qwen_vl_media_processing.py 第 273–282 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L273-L282)

![qwen_vl_media_processing.py 红框标出第 276 至 281 行，抽帧数量影响每帧像素预算](plates/code-17-qwen_vl_media_processing-273.png)

<details>
<summary>展开源码 · 抽帧数量影响每帧像素预算</summary>

```python
nframes, _, height, width = video.shape
min_pixels = video_config.get("min_pixels", VIDEO_MIN_PIXELS)
total_pixels = video_config.get("total_pixels", VIDEO_TOTAL_PIXELS)
max_pixels = max(
    min(
        video_config.get("max_pixels", VIDEO_MAX_PIXELS),
        total_pixels / nframes * FRAME_FACTOR,
    ),
    int(min_pixels * 1.05),
)
```

</details>

红框里的 `total_pixels / nframes * FRAME_FACTOR` 是计算每帧像素上限时的一项。固定总预算，抽帧数翻倍，这一项减半。最终结果还受单帧上限、最低像素和[尺寸对齐](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/qwen_vl_media_processing.py#L286-L306)影响。不能据此推断每次加倍抽帧都会把画面缩小一半。本次两轮都维持 448 × 448，脚本会检查这个条件。

对于几分钟的视频，可以先用低密度抽样找到持续时间长的操作，例如打开柜门、取出工具。再把原片中对应区间单独切出来，加密抽帧。若任务是不能漏掉任何一次短闪，第一轮漏掉的事件就不会有机会进入第二轮。此时应该先用已知事件的原片测覆盖率，必要时逐帧检查。

### 用最长采样间隔检查漏帧风险

对于本例这样的恒定帧率素材，可以把要求说得更具体。假设每次灯亮一定连续覆盖 3 帧，只要任意连续 3 帧中至少有一个采样点，就不会整段漏掉。这里已经保留了首尾帧，因此只需检查相邻帧号的最大差值。

每秒抽 4 帧这一轮，最大差值是 7，例如从 18 跳到 25。中间有 6 个连续帧没看到，一次三帧长的事件完全可能落在里面。若必须覆盖任意连续三帧，帧号差值最多只能是 3。验证时可以直接对日志里的帧号列表算 `max(b - a for a, b in zip(indices, indices[1:]))`。这一步检查抽样覆盖，能否从画面认出亮灯还要另测。

## 5. 复现实验与现场排查

```text
fps 2 indices [0, 13, 26, 39, 52, 66, 79, 92, 105, 119] lit []
lit if shifted to 52-54 [52]
tags 0.3 1.4 2.5 3.6 4.7
visual 980 timestamp tokens 30 total 1024 first span (9, 204)
fps 4 indices [0, 6, 12, 18, 25, 31, 37, 43, 50, 56, 62, 68, 75, 81, 87, 93, 100, 106, 112, 119] lit [56]
lit if shifted to 52-54 []
tags 0.1 0.6 1.2 1.7 2.2 2.7 3.2 3.8 4.3 4.8
visual 1960 timestamp tokens 60 total 2044 first span (9, 204)
lamp pair [50, 56] tag <2.2 seconds> span (825, 1020)
short clip: 24 frames at 24 fps, target 2 -> 4
```

`lit` 是从抽中画面的亮度读回来的帧号。`lit if shifted to 52-54` 是把点灯时间提前三帧后的结果。`tags` 是送进分词器的时间文字中提取的秒数。两个列表和 `span` 分别回答三件事，灯有没有出现、模型收到哪段时间文字、视觉特征该写到哪里。

排查真实视频时可以沿同一顺序做三次核对。

1. 把事件发生的原片帧号区间与抽样帧号取交集。交集为空，先调整采样。交集非空，再检查抽到的画面缩放后能否辨认。
2. 保留同组帧号、帧率和格式化后的时间文字。对可变帧率视频，平均帧率算出的秒数可能偏离实际播放时间，要和原片每帧的显示时间戳（PTS）核对。
3. 核对时间组数、视觉网格和每组的起止下标。复测时固定原片和预处理配置。比较模型之前，先让两边看到同一组画面和时间文字。

### 在本机复现

把 [lab.py](media-lab/lab.py) 和 [sglang-source.zip](media-lab/sglang-source.zip) 放进同一个空目录，保留压缩包原样。脚本校验摘要后载入 [SGLang `f85f186`](https://github.com/sgl-project/sglang/commit/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6) 的相关函数。正文截图取自标注的 GitHub 源文件，红框是阅读标记。

本次运行使用 Windows、Python 3.12.14 和 CPU 版 PyTorch。下面给出 Linux 下的环境准备和运行命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.4
python -m pip install tokenizers==0.20.3
curl -fL 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/tokenizer.json' -o tokenizer.json
python lab.py video tokenizer.json
```

脚本用可控的帧源按索引生成画面，尺寸相同的缩放步骤直接返回原张量。使用 SGLang 的选帧、时间换算、占位符展开、位置计算和实际分词器。没有解码压缩视频、执行视觉模型或生成回答。这里记录的是输入检查结果，无法据此估算视频吞吐或模型识别率。
