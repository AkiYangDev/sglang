# Qwen2-Audio 的录音长度、有效帧与音频占位符

把两段录音放进同一条请求。第一段 1 秒，第二段 1.03 秒。预处理后打印张量形状，两段都是 `128 × 3000`。再看提示词，第一段占了 25 个位置，第二段占了 26 个。

两段声音最终会拼成一个矩阵。第一段要是少算一行，读取第二段时就可能从第一段的末尾开始。排查时，要把编码器留下的行数和提示词为每段声音留出的位置逐一配对。

![两段音频从波形到语言模型的长度变化](plates/lab-wave.png)

图中前两步用实际波形和特征提取器测量，后两步按 SGLang 的长度函数计算。为了直接观察第二段究竟读到了谁的内容，后面的切片实验用 1 和 2 标记两段特征。本文没有运行语音识别模型。

## 1. 采样点、声学帧和语言模型位置

录音文件里的波形可以想成一条曲线。录音设备以固定间隔记录波形的振幅，每次得到一个采样点。对照 [Qwen2-Audio-7B-Instruct 的预处理配置](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct/blob/main/preprocessor_config.json)，送进特征提取器的波形每秒有 16,000 个采样点。如果输入原本是 48 kHz，要按实际重采样后的波形计数。

模型需要知道不同频段的声音强弱。特征提取器每次观察一小段波形，得到一列按频带排列的数，再沿时间向前移动。这个例子使用 128 个梅尔频带，分析窗口为 400 个采样点，移动一步为 160 个采样点。窗口宽 25 毫秒，相邻两次只隔 10 毫秒，观察范围有重叠。

由此可以读懂 `[2, 128, 3000]`。2 是录音条数，128 是每个时刻的频带数，3,000 是补齐后的时间轴长度。沿时间方向的一列就是一帧。1 秒录音的有效部分有 100 帧，1.03 秒有 103 帧。剩下的位置是为了凑齐模型要求的输入形状而补的。

用来分辨有效位置的是一串 1 和 0，叫作掩码。第一段前 100 项为 1，其余位置为 0。**录音中间自带的静音也算有效时长。** 掩码标记的是原始录音覆盖的范围，没在检测人声。

<details>
<summary>特征提取的一个版本差异 · 同一条录音返回两种长度的掩码</summary>

这次在 CPU 上用 Transformers 4.46.3 直接调用 `WhisperFeatureExtractor` 时，我先在构造函数里设了 `return_attention_mask=True`。1 秒录音返回的掩码宽度仍为 480,000，有效部分为 16,000。再把同一参数显式传给调用函数，宽度变为 3,000，有效部分为 100。

[Transformers 4.46.3 · feature_extraction_whisper.py 第 310–320 行](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/whisper/feature_extraction_whisper.py#L310-L320)

![feature_extraction_whisper.py 红框标出第 314 至 316 行，调用时显式要求掩码才按帧步长取样](plates/code-18-feature_extraction_whisper-310.png)

<details>
<summary>展开源码 · 调用时显式要求掩码才按帧步长取样</summary>

```python

else:
    padded_inputs["input_features"] = input_features

if return_attention_mask:
    # rescale from sample (48000) to feature (3000)
    padded_inputs["attention_mask"] = padded_inputs["attention_mask"][:, :: self.hop_length]

if return_token_timestamps is not None:
    padded_inputs["num_frames"] = [len(raw_speech_i) // self.hop_length for raw_speech_i in raw_speech]
```

</details>

看第 314 行判断的是这一次调用传入的参数。第 316 行的 `:: self.hop_length` 表示从第 0 项开始每隔 160 项取一个值。`480,000 ÷ 160 = 3,000`。这行上面的注释把采样点数少写了一个零，应该按配置和实际切片复算。

[Transformers 4.46.3 · processing_qwen2_audio.py 第 90–101 行](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2_audio/processing_qwen2_audio.py#L90-L101)

![processing_qwen2_audio.py 红框标出第 94 至 99 行，完整处理器调用时显式传入掩码参数](plates/code-18-processing_qwen2_audio-90.png)

<details>
<summary>展开源码 · 完整处理器调用时显式传入掩码参数</summary>

```python
    raise ValueError("You need to specify either a `text` input to process.")
inputs = self.tokenizer(text, padding=padding, **kwargs)

if audios is not None:
    audio_inputs = self.feature_extractor(
        audios, sampling_rate=sampling_rate, return_attention_mask=True, padding="max_length", **kwargs
    )
    audio_inputs["feature_attention_mask"] = audio_inputs.pop(
        "attention_mask"
    )  # rename attention_mask to prevent conflicts later on
    inputs.update(audio_inputs)
```

</details>

这个版本的 Qwen2-Audio 处理器会在调用时明确传入 `return_attention_mask=True`，然后把结果改名为 `feature_attention_mask`，避免和文字掩码混淆。上面的差异出现在单独调用特征提取器的实验里。排查其他版本先打印掩码和声学特征最末一维，确认是否已经处在同一个单位，避免再手工除一次 160。

</details>

## 2. 一秒钟的声音占 25 个位置

[SGLang · qwen_audio.py 第 131–145 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_audio.py#L131-L145)

![qwen_audio.py 红框标出第 140 至 144 行，按每段音频的有效帧数计算输出长度](plates/code-18-qwen_audio-131.png)

<details>
<summary>展开源码 · 按每段音频的有效帧数计算输出长度</summary>

```python
self._warn_if_audio_exceeds_window(base_output.audios)

mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
    base_output, self.mm_tokens
)

assert "feature_attention_mask" in ret, (
    "feature_attention_mask not found in processor output"
)
input_lengths = ret["feature_attention_mask"].sum(dim=-1)
input_lengths = (input_lengths - 1) // 2 + 1
output_lengths = (input_lengths - 2) // 2 + 1

mm_items[0].audio_feature_lens = output_lengths
```

</details>

红框第 140 行沿最后一维求和。两段音频各自得到有效帧数。第 141、142 行分别对应两次缩短时间轴的操作。`//` 是整除，余数会被舍去，取整顺序在第二段上尤其重要。

| 步骤 | 1 秒 | 1.03 秒 |
| --- | ---: | ---: |
| 有效声学帧 `F` | 100 | 103 |
| `(F − 1) // 2 + 1` | 50 | 52 |
| `(上一行 − 2) // 2 + 1` | 25 | 26 |

第一步相当于除以 2 后向上取整，第二步相当于除以 2 后向下取整。以 103 为例，先到 52，再到 26。直接写 `103 // 4` 会得到 25。只用整秒录音做测试，恰好很容易把这个差一行的错误藏住。

<details>
<summary>换模型时重新核对时间轴的缩短规则</summary>

[SGLang · preprocessor.py 第 868–879 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/preprocessor.py#L868-L879)

![preprocessor.py 红框标出第 869 至 875 行，按模型类型选择不同的下采样规则](plates/code-18-preprocessor-868.png)

<details>
<summary>展开源码 · 按模型类型选择不同的下采样规则</summary>

```python
def _get_feat_extract_output_lengths(self, feature_lens):
    if self.model_type in ["qwen2_audio", "qwen2_5_omni"]:
        input_length = (feature_lens - 1) // 2 + 1
        return (input_length - 2) // 2 + 1
    elif self.model_type in ["qwen3_asr", "qwen3_omni_moe"]:
        input_lengths_leave = feature_lens % 100
        feat_lengths = (input_lengths_leave - 1) // 2 + 1
        output_lengths = (
            ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (feature_lens // 100) * 13
        )
        return output_lengths
    elif self.model_type == "mimo_v2":
```

</details>

看第 869 行和 872 行的模型分支。把有效帧数固定为 100，Qwen2-Audio 这条路径得 25，`qwen3_asr` 分支把一个完整的百帧块计为 13，余下零帧再贡献 0。脚本最后一行直接调用后者验证了 13。这里比较的是同一帧数输入下的长度函数，不能据此比较两款模型的速度和转写质量。

</details>

### 每次加长 10 毫秒的边界测试

再生成五段音频，每次延长 160 个采样点，恰好是一个帧步长。下面的有效帧数取自实际掩码，输出行数由 SGLang 的长度函数计算。

| 时长 | 有效帧 | 第一次折算 | 输出行数 |
| --- | ---: | ---: | ---: |
| 1.00 秒 | 100 | 50 | 25 |
| 1.01 秒 | 101 | 51 | 25 |
| 1.02 秒 | 102 | 51 | 25 |
| 1.03 秒 | 103 | 52 | **26** |
| 1.04 秒 | 104 | 52 | 26 |

第一处变化发生在 101 帧。第一次折算已经多了一行，第二次折算时 51 除以 2 仍然只取 25。直到 103 帧，中间长度才凑成 52。这也是开头特意把第二段选为 1.03 秒的原因。

## 3. 两段录音拼成 51 行

编码器输出的每一行是一组向量，语言模型在对应位置使用这组向量。为了看清拼接过程，可以暂时把一整行数缩成一个标记，属于第一段的写 1，属于第二段的写 2。

[SGLang · qwen2_audio.py 第 104–118 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/models/qwen2_audio.py#L104-L118)

![qwen2_audio.py 红框标出第 113 至 118 行，先逐条裁掉补齐的行，再拼接](plates/code-18-qwen2_audio-104.png)

<details>
<summary>展开源码 · 先逐条裁掉补齐的行，再拼接</summary>

```python
def get_audio_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
    # Extract audio features from input items
    input_features = torch.cat([item.feature for item in items], dim=0).type(
        self.audio_tower.dtype
    )

    audio_embeds = self.audio_tower(input_features).last_hidden_state
    audio_embeds = self.multi_modal_projector(audio_embeds)

    audio_feature_lens = torch.cat([item.audio_feature_lens for item in items])
    new_embeds = []
    for i, d in zip(audio_feature_lens, audio_embeds):
        new_embeds.append(d[: i.item()])

    return torch.cat(new_embeds, dim=0)
```

</details>

第 110、111 行先经过音频编码器，再做投影，让输出宽度适合语言模型。红框第 115 行把每段的长度 `i` 和自己的结果 `d` 配对。`d[:i.item()]` 只保留这段开头的有效部分，最后把各段沿行拼接。

按 3,000 帧的完整窗口计算，每段会有 750 行。实验给每段准备了这么多行标记。第一段留前 25 行，第二段留前 26 行，共 51 行。若把两份各 750 行的结果直接拼起来，再取最前面 51 行，取到的就全是第一段的内容。**先分段裁剪再拼接，才会在下标 25 处切换到第二段。**

### 提示词给声音留出的范围

文本里的音频占位符是一个特殊编号，用来指出这里要接入一段声音。语言模型实际需要给这段声音的每一行向量留一个位置。实验用下面的顺序构造输入，三个“文字”各只占一个编号。

```text
文字  开始 A  占位 A  结束 A  文字  开始 B  占位 B  结束 B  文字
```

[SGLang · base_processor.py 第 681–697 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/base_processor.py#L681-L697)

![base_processor.py 红框标出第 685 至 686 行，读出当前这段音频的位置数](plates/code-18-base_processor-681.png)

<details>
<summary>展开源码 · 读出当前这段音频的位置数</summary>

```python
        spatial_merge_size**2
    )
    mm_token_id = video_token_id
    video_idx += 1
elif modality == Modality.AUDIO:
    mm_token_num = int(audio_seq_lens[audio_idx].item())
    mm_token_id = audio_token_id
    audio_idx += 1
else:
    raise ValueError(f"Invalid modality: {modality}")
assert cur_idx <= mm_start_idx

input_ids.extend(prompt[cur_idx : mm_start_idx + 1])
mm_offset_start = len(input_ids)
input_ids.extend([mm_token_id] * mm_token_num)
cur_idx = (
    mm_start_idx + 2
```

</details>

第 686 行取出当前音频应占的位置数。第 693 行把文字和开始标记写入，第 695 行重复写入相同的占位编号。[后续代码](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/base_processor.py#L696-L703)记录首尾都包含的范围。两个占位符分别展开为 25 和 26 个位置。总长度从 9 变成 `9 − 2 + 25 + 26 = 58`。

| 片段 | 音频特征矩阵下标 | 提示词下标 |
| --- | --- | --- |
| 第一段 A | 0 至 24 | 2 至 26 |
| 第二段 B | 25 至 50 | 30 至 55 |

第二段的起点在两处相差 5。提示词多了最前面的文字、A 开始、A 结束、中间的文字、B 开始。用提示词下标 30 去切特征矩阵，就会丢掉 B 开头五行。

[SGLang · qwen_audio.py 第 90–103 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_audio.py#L90-L103)

![qwen_audio.py 红框标出第 91 至 96 行，按已经消耗的行数切出下一段音频特征](plates/code-18-qwen_audio-90.png)

<details>
<summary>展开源码 · 按已经消耗的行数切出下一段音频特征</summary>

```python
for modality, offset in zip(modality_list, offsets):
    num_tokens = offset[1] - offset[0] + 1
    embedding_start = consumed_per_modality.get(modality, 0)
    embedding_slice = embeddings[modality][
        embedding_start : embedding_start + num_tokens
    ]
    consumed_per_modality[modality] = embedding_start + num_tokens
    mm_items.append(
        MultimodalDataItem(
            modality=modality,
            offsets=[offset],
            precomputed_embeddings=embedding_slice,
        )
    )
```

</details>

第 91 行先根据首尾下标算出长度 `55 − 30 + 1 = 26`。第 92 行另查已经用掉的音频特征行数，得到 25，实际切片是 `[25:51]`。这里的 51 不在切片内。

## 4. 同名长度字段在两处的单位

分开部署后，编码器传回特征，语言模型侧根据长度重建提示词。两个地方都能看到 `audio_feature_lens`，但读到的数值相差约四倍。

| 读取位置 | 这两段录音的值 | 单位 |
| --- | --- | --- |
| `get_mm_data` 入口参数 | 100、103 | 有效声学帧 |
| 重建后 `mm_items[0]` 上的字段 | 25、26 | 语言模型位置 |

[SGLang · qwen_audio.py 第 70–85 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_audio.py#L70-L85)

![qwen_audio.py 红框标出第 79 至 84 行，从声学帧数推导占位符数量](plates/code-18-qwen_audio-70.png)

<details>
<summary>展开源码 · 从声学帧数推导占位符数量</summary>

```python
def get_mm_data(self, prompt, embeddings, **kwargs):
    audio_feature_lens = kwargs.get("audio_feature_lens", None)

    # Convert audio_feature_lens to token counts for build_input_ids
    output_lengths = None
    input_lengths = None
    if audio_feature_lens is not None:
        if audio_feature_lens.dim() > 1:
            audio_feature_lens = audio_feature_lens.flatten()
        input_lengths = (audio_feature_lens - 1) // 2 + 1
        output_lengths = (input_lengths - 2) // 2 + 1

    input_ids, offsets, modality_list = self.build_input_ids(
        prompt,
        audio_seq_lens=output_lengths,
    )
```

</details>

红框把传入的长度再折算两次，然后交给 `build_input_ids` 展开占位符。[第 105、106 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_audio.py#L105-L106)才把折算后的数组挂到第一个条目上。这里的下标 0 表示数组存放的位置，里面仍然有两段录音各自的长度。

<details>
<summary>分离部署的源码对应关系</summary>

在 [Encoder 预处理](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/preprocessor.py#L852-L862)里，原始长度保存在 `audio_feature_lens_raw`，输出长度保存在 `audio_feature_lens`。发送给接收端的[音频长度字段](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/preprocessor.py#L63-L68)选了带 `_raw` 的那个。[接收端组装参数](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L714-L722)时又把这些原始长度放入名为 `audio_feature_lens` 的参数，交给上图的处理器。

因此要判断一个值是否需要再折算一次，应该查它由哪一行产生、下一行拿它做什么。只看变量名无法确定单位。

</details>

![把输出行数当帧数重复缩短时，B 的切片落回 A](plates/lab-spans.png)

实验故意把已经算好的 `[25, 26]` 当成原始帧数再传一次。两段都被折成了 6 行，第二段从下标 6 开始，取到的仍是第一段的标记。这个负例直接调用输入重建函数，后面的整模校验没有运行。它解释了错误切片如何产生，不能据此断定服务正常路径存在串音。

## 5. 30 秒窗口外的声音被截掉了

再换一组输入。第三条录音是 30 秒静音。第四条保留完全相同的前 30 秒，只在最后追加一秒 440 Hz 的纯音。比较两条输入的梅尔特征，结果逐元素相等。

[SGLang · qwen_audio.py 第 24–32 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_audio.py#L24-L32)

![qwen_audio.py 红框标出第 29 至 32 行，将特征提取器设为按窗口截断](plates/code-18-qwen_audio-24.png)

<details>
<summary>展开源码 · 将特征提取器设为按窗口截断</summary>

```python
self.ATTR_NAME_TO_MODALITY.update({"feature_attention_mask": Modality.AUDIO})

# Qwen2-Audio's audio tower requires exactly 3000 mel frames (a fixed
# 30s window); its HF feature extractor truncates to that by default.
# BaseMultimodalProcessor otherwise passes ``truncation=False`` to audio
# processors (needed by chunking encoders), which would feed >3000-frame
# mel for clips longer than 30s and make the tower raise. Force
# truncation so long clips are capped to the model's window.
self.audio_config = {**self.audio_config, "truncation": True}
```

</details>

红框设置 `truncation=True`。这款模型的特征提取窗口固定为 30 秒，超过 480,000 个采样点的尾部在进入音频编码器之前就被截掉了。两条录音都留下 3,000 帧，对应 750 行。

[SGLang · qwen_audio.py 第 53–68 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_audio.py#L53-L68)

![qwen_audio.py 红框标出第 60 至 65 行，超过上限时打印原时长和窗口大小](plates/code-18-qwen_audio-53.png)

<details>
<summary>展开源码 · 超过上限时打印原时长和窗口大小</summary>

```python
def _warn_if_audio_exceeds_window(self, audios) -> None:
    # Qwen2-Audio's encoder is a single fixed 30s window, so
    # warn user if audio is truncated.
    feature_extractor = self._processor.feature_extractor
    max_samples = int(
        feature_extractor.sampling_rate * feature_extractor.chunk_length
    )
    for audio in audios:
        if isinstance(audio, np.ndarray) and audio.shape[-1] > max_samples:
            logger.warning(
                "Qwen2-Audio input is %.1fs but the encoder window is %ds; "
                "only the first %ds will be transcribed (audio truncated).",
                audio.shape[-1] / feature_extractor.sampling_rate,
                feature_extractor.chunk_length,
                feature_extractor.chunk_length,
            )
```

</details>

这段检查针对传入的 NumPy 波形，先用采样率乘窗口长度算上限，超过时记录警告。日志里能看到原始时长和实际保留的时长。如果上游已经裁过一遍，这里看到的波形可能没有超限，因此还要核对上传原件的时长。

长录音需要保留尾声时，可以在上游按时间分段，给每段记录它在原片中的开始时刻。断点尽量落在停顿处。若保留少量重叠以免截断单词，拼接转写结果时还要对重叠部分去重。验证时在开头、分界两侧和最后一秒分别放可识别的标记，逐段检查有没有缺失或重复。

## 6. CPU 实验与复核顺序

```text
WARNING Qwen2-Audio input is 31.0s but the encoder window is 30s; only the first 30s will be transcribed (audio truncated).
mask width: implicit 480000 explicit 3000
mel [4, 128, 3000] valid [100, 103, 3000, 3000] rows [25, 26, 750, 750]
same mel for silence and silence + late tone: True
raw spans [(2, 26), (30, 55)] markers [1, 2] input 58
twice spans [(2, 7), (11, 16)] markers [1, 1] input 19
boundary [100, 101, 102, 103, 104] rows [25, 25, 25, 26, 26]
qwen3_asr rows for 100 frames: 13
```

- `valid` 是四条波形在时间轴上的有效帧数。30 秒全静音仍然有 3,000 个有效帧。
- `boundary` 对应第 2 节每次延长 10 毫秒的五段录音。`raw` 使用原始帧数。`markers [1, 2]` 表示第二段开头取到了标记 2。`twice` 是重复折算的负例，第二个标记变成 1。
- `same mel ... True` 比较的是实际提取的特征。裁剪和拼接这部分用固定标记代替音频网络输出，便于直接读出来源。

现场排查也可以按这个顺序。先保留重采样后的采样点数，确认尾部还在。再对齐特征时间宽度与掩码宽度，求每段有效帧数。最后逐段核对编码器保留的行数、特征切片和提示词范围。两段合计为 51 行并不能排除第一段多拿了一行、第二段少拿了一行。

### 在本机复现

把 [lab.py](media-lab/lab.py) 和 [sglang-source.zip](media-lab/sglang-source.zip) 放进同一个空目录，保留压缩包原样。脚本校验摘要后载入 [SGLang `f85f186`](https://github.com/sgl-project/sglang/commit/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6) 的相关函数。正文截图取自标注的 GitHub 源文件，红框是阅读标记。

本次运行使用 Windows、Python 3.12.14 和 CPU 版 PyTorch。下面给出 Linux 下的环境准备和运行命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.4
python -m pip install transformers==4.46.3 tokenizers==0.20.3
python lab.py audio
```

脚本按上述配置构造特征提取器，使用合成波形，不需要录音文件和模型权重。脚本中的测试占位编号只用于核对位置，不对应线上词表。
