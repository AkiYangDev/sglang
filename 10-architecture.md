# SGLang 与 vLLM Ascend 多模态架构对比

在同一台 Ascend 服务器上，我们先后用 SGLang 和 vLLM Ascend 跑 DeepSeek V4.1 Flash 1214。给两套服务发同一张猫图，请模型用一个英文单词说出动物名。再换成狗的照片，提问保持原样。

| 输入 | 回答 | SGLang 输入长度 | vLLM Ascend 输入长度 |
| --- | --- | ---: | ---: |
| 横图，574 × 424 | Cat | 219 | 219 |
| 竖图，424 × 574 | Dog | 223 | 223 |

两张照片的像素数相同，切出来的小块一样多。竖图多占的四个输入位置，**恰好是多出来的四个换行**。

对于同一张图，两套服务预留的位置数相同，分配工作的方式却不一样。第 2 节用一张小图演示这个区别。**第二轮还有六行图片内容要读，新编码的图片却是零张。** 顺着这六行往下查，就能看清两套框架分别把工作交给了谁。

每个图片位置最终要放一串数，叫作向量（embedding）。一个位置放一行向量，所有行排在一起，就是语言模型要读的输入矩阵。

[同一句提问](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L22-L25) · [SGLang 返回记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-check.jsonl) · [vLLM Ascend 返回记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vl-check.jsonl)

先把后面会用到的三组输入放在一起。

| 输入 | 用来核对的数字 |
| --- | --- |
| 猫、狗各问一次动物名 | 猫图占 206 行，狗图占 210 行。加上问题后分别为 219 和 223 |
| 第 2 至 4 节的手算例子 | 只画四个内容格，连同换行和边界共 8 行，分两轮读完 |
| 第 5、6 节的猫图描述题 | 仍是 206 行图片，换了问题，整条输入变成 228 行 |

## 1. 横图和竖图相差四行

先看语言模型读到的内容。蓝格是画面内容，橙格是模型学到的换行标记。每一个格子都要在输入矩阵里占一行。

![横图是十二排十六列，竖图是十六排十二列。两张图各含 192 个内容位置，竖图多四个换行。](plates/arch-grid.png)

猫图有 12 排，每排 16 格。按从左到右、从上到下的顺序读，每排读完加一个换行，整张图前后各放一个边界。算下来是 `12 × (16 + 1) + 2 = 206` 行。狗图的长短边刚好调换，`16 × (12 + 1) + 2 = 210` 行。

从两条请求的输入长度里扣掉图片，`219 − 206` 和 `223 − 210` 都剩 **13**，对应同一句提问、聊天模板等占用的位置。后面做性能测试用的是更长的英文描述题，猫图仍占 206 行，整条请求变成了 **228** 个位置。

图片占多少位置，由这款模型的规则决定。接下来对比两边怎样安排这些行的计算和写入。

<details>
<summary>从 574 × 424 像素算到 206 行</summary>

视觉 Transformer（ViT）先把照片切成小块，每块称为一个 patch。处理器会先规划一张能被块边长整除的画布。按[样本尺寸](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/README.md)和[视觉配置](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_preprocess.py#L41-L48)，这张猫图的计算过程如下。

1. 原图面积小于 295,936 像素。宽和高都乘以 `√(295936 ÷ (574 × 424))`，取整得 632 × 467。
2. 宽高分别向上取到 14 的倍数，画布为 644 × 476。每块 14 × 14 像素，得到 34 排、46 列，共 **1,564 块**。
3. 对齐层每个方向按 3 个块一组，边缘不满 3 个也保留。34 排变成 12 排，46 列变成 16 列，共 **192 个内容位置**。
4. 加 12 个换行和首尾两个边界，得到 **206 行向量**。每行宽度是 5,120，所以在设备记录里能找到 `[206, 5120]`。

两边的尺寸计算见 [SGLang](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L94-L116) 和 [vLLM](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/deepseek_v41/common/mm_preprocess.py#L151-L165)。大图还要检查最大位置预算，不能直接沿用这张小图的放大比例。

</details>

### 图片在两套框架里的传递方式

调度器决定本轮处理哪些请求、每条请求处理多少位置。执行器接到这一批工作，调用模型完成计算。在这组固定版本里，两边交给执行器的信息有一处重要区别。

- **SGLang** 把本轮的输入范围和图片信息带入模型。模型准备输入时，查哪些图需要新算，哪些行可以复用。
- **vLLM** 在调度时还会列出待编码的图片编号，执行器据此算图，再按本轮范围取行。**vLLM Ascend** 接入了这套流程，提供模型封装和 NPU 实现。

![同一条请求在两套实现中的调用关系。左侧在模型准备输入时找出缺失图片，右侧由调度器先列出图片编号。](plates/arch-calls.png)

左图对应 [SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) 的实验版本，右图里的调度和执行代码分布在两个仓库。源码截图链接到实测时的提交，版本和启动条件列在第 6 节。

<details>
<summary>图片缩放在前端和 NPU 之间的分工</summary>

两边可以先算出网格尺寸，再决定在哪里做像素运算。这个细节影响计时。

- SGLang 的 [Ascend 图像处理器](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L81-L87) 允许把 [RGB 像素和缩放计划](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L161-L183) 一起交给后面的工作进程。遇到超出支持范围的缩小比例，会改走 CPU。选择设备路径时，[取到计划后](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L44-L53) 才在 [NPU 上缩放、补边、切块并归一化](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L346-L362)。
- 这版 vLLM Ascend [注册了 vLLM 的处理器](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L50-L68)。沿着 [load_image](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/deepseek_v41/common/mm_preprocess.py#L162-L181) 往下看，PIL 先调整尺寸，NumPy 再改变数组布局，得到按 patch 排好的像素。打开归一化时，还会查表生成 BF16 数据。

因此，测到某边的图像处理器先返回，可能只是因为它把缩放留到了后面。比较完整视觉路径时，可以从相同的 JPEG 字节开始，直到得到按图分好的完整向量。若要测用户等待时间，还得继续跟到首段文字返回。

</details>

## 2. 分两轮读一张图，第二轮只取剩下的行

模型读入提示词的过程叫预填充（Prefill）。如果本轮的计算预算只够读一部分输入，剩余位置会留给下一轮，称为分块预填充。**一张图可以整张编码，再分两轮把结果交给语言模型。**

下面用一个教学例子演示分块。前面实测的猫图在第 5 节采集时一次就读完了。

把网格缩成两排两列，四个格子依次记为甲、乙、丙、丁。加上边界和换行，图片占八个位置。请求 B 在图片前有三个文本位置，图片后还有一个，一共十二个。编号从 0 开始，`[0:5]` 表示读第 0 到第 4 位，停在第 5 位之前。下面用「换」表示换行。

| 分块 | 请求位置 | 内容 |
| --- | --- | --- |
| `B[0:5]` | 0 至 4 | 文 文 文 始 甲 |
| `B[5:12]` | 5 至 11 | 乙 换 丙 丁 换 末 文 |

假设允许切进图片，第一轮没有现成结果，第二轮还保留着第一轮的编码结果。第一轮虽然只用到「始、甲」，但计算甲的特征时，视觉注意力要参考整张图。

| 本轮处理范围 | 语言模型读入 | 其中的图像行 | 新编码的图片 |
| --- | ---: | ---: | ---: |
| 第一轮 `B[0:5]` | 5 个位置 | 2 行 | 1 张 |
| 第二轮 `B[5:12]` | 7 个位置 | 6 行 | 0 张 |

第二轮的「6 行、0 张」是读调度日志时最容易混淆的两个数。编码清单记录还要算哪些图片，输入矩阵记录语言模型这轮要读哪些内容。

<details>
<summary>源码对照 · 图片起点为 3，末位为 10</summary>

[SGLang · deepseek_v41.py 第 337–347 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/processors/deepseek_v41.py#L337-L347)

![deepseek_v41.py 红框标出第 339 至 344 行，占位符数量与含末位的图像区间](plates/code-11-deepseek_v41-337.png)

<details>
<summary>展开源码 · 占位符数量与含末位的图像区间</summary>

```python
count = num_image_tokens(artifact.n_llm_h, artifact.n_llm_w)
start = len(tokens)
tokens.extend([self.image_token_id] * count)
item = MultimodalDataItem(
    modality=Modality.IMAGE,
    feature=artifact.feature,
    offsets=[(start, start + count - 1)],
    model_specific_data=metadata,
)
item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
items.append(item)
```

</details>

这个例子里，图像段从第 3 位开始。SGLang 第 337 行先算长度，第 338 行保存当前文本长度 3。第 339 行把同一个图片编号重复八次。第 343 行的 `offsets` 记作 `[(3, 10)]`，**末位 10 包含在内**。这条记录还带着图像数据和网格信息。若只记下重复的八个整数，后面就找不到这张猫图的像素了。

[vLLM · mm_preprocess.py 第 432–448 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/deepseek_v41/common/mm_preprocess.py#L432-L448)

![mm_preprocess.py 红框标出第 435 至 441 行，把全部八个位置标记为需要写入向量](plates/code-11-mm_preprocess-432.png)

<details>
<summary>展开源码 · 把全部八个位置标记为需要写入向量</summary>

```python
image_token_id = self.info.get_image_placeholder_token_id()
validate_image_sentinel_ids(self.info.get_tokenizer())

def get_image_replacement(item_idx: int) -> PromptUpdateDetails:
    grid: torch.Tensor = out_mm_kwargs["image"][item_idx]["llm_grid"].data
    # Every span position carries image_token_id; the roles live in
    # ``types``. All of them are embed positions (delimiters get the
    # learned vectors from embed_multimodal, not the embed table).
    full = [image_token_id] * num_image_tokens(*grid.tolist())
    return PromptUpdateDetails.select_token_id(full, image_token_id)

return [
    PromptReplacement(
        modality="image",
        target=[image_token_id],
        replacement=get_image_replacement,
    ),
```

</details>

vLLM 第 436 行取出 `llm_grid`，第 440 行同样展开八个编号。第 441 行把八个位置都选为要填向量的位置。每张图的 [MultiModalFeatureSpec](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/multimodal/inputs.py#L344-L369) 把数据、标识和位置放在一起。其中 [PlaceholderRange](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/multimodal/inputs.py#L122-L153) 用 `offset=3, length=8` 表示这段区域。转换成 Python 切片是 `[3:11]`，右边的 11 留给后面的文字。

此时八个位置的编号相同，职责却不同。vLLM 用 `types` 区分格子、换行和边界。SGLang 的 NPU 实现可以直接根据网格形状拼出这个顺序。第 3 节会看到对应代码。

长度公式见 [SGLang](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L49-L50) 和 [vLLM](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/deepseek_v41/common/mm_preprocess.py#L93-L94)。

</details>

### SGLang 在模型前向里找到缺失的图片

[SGLang · deepseek_v4.py 第 5472–5487 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/models/deepseek_v4.py#L5472-L5487)

![deepseek_v4.py 红框标出第 5481 至 5486 行，图文输入在模型中进入 NPU 分支](plates/code-11-deepseek_v4-5472.png)

<details>
<summary>展开源码 · 图文输入在模型中进入 NPU 分支</summary>

```python
if (
    getattr(self, "vision", None) is not None
    and not forward_batch.forward_mode.is_decode()
    and not forward_batch.forward_mode.is_target_verify()
    and forward_batch.mm_inputs is not None
    and any(x is not None for x in forward_batch.mm_inputs)
):
    if input_embeds is not None:
        raise ValueError("Cannot combine input_embeds and image inputs")
    if input_ids.device.type == "npu":
        from sglang.srt.hardware_backend.npu.dsv4.vision_inputs import (
            prepare_image_embeddings,
        )

        return prepare_image_embeddings(self, input_ids, forward_batch)
    input_embeds = self._prepare_mm_embeddings(input_ids, forward_batch)
```

</details>

从 [forward 的入口](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/models/deepseek_v4.py#L5500-L5517) 看，模型先调用 `prepare_language_model_inputs`。红框里的 NPU 分支会进入 `prepare_image_embeddings`。上面几行把普通逐词生成（Decode）和投机解码的目标验证排除在外。投机解码指先提出几个候选词，再由主模型一起核验。模型已经读过图片，续写时通常沿用前面计算的上下文。

在这个入口，调度器已经给出了每条请求之前读了多少位置，以及这轮再读多少。对 B 来说，第一轮是 `0 + 5`，第二轮是 `5 + 7`。NPU 模块把这两组长度和图片范围交给 [按图处理的公共逻辑](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L116-L131)。

1. [检查交集](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L311-L320)。第一轮只读到图片的「始、甲」，但这张图的完整长度仍是八。视觉网络需要整张图的上下文。
2. [检查留下的行和图像缓存](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L610-L660)。先看前一个分块有没有留下可用的行，再查整图结果。相同缓存键和预期长度的缺失项会合并。
3. [批量计算缺失项](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L663-L680)。结果按图返回，再由 [分块函数](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L816-L831) 取出本轮需要的部分。下一轮能取到余下的六行时，就不用重跑这张图的 ViT。

再看第二轮读的六行存在哪里。SGLang [把请求编号、图片标识和原始位置放进键里](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L355-L373)。整份结果已有缓存持有时，可以继续引用它。否则，[保留逻辑](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L388-L424) 会把没读完的后缀复制出来。这样即使下一次编码复用了原来的缓冲区，这张图的「乙」也还在。

这个区别会影响行号。若手里保存的是八行完整结果，「乙」在第 2 行。若只留下从「乙」开始的六行，它在这块存储里就是第 0 行。[切片代码](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L323-L337) 因此还要减去 `first_row`。第 4 节换算位置时仍然沿用完整图片的编号。

这段代码位于 `mm_schedule.py`，但调用它的是模型输入准备函数。只看文件名，容易把它误读成服务端排队时就完成了视觉编码。

### vLLM 在调度结果里单独列出图片编号

[vLLM · output.py 第 298–305 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/output.py#L298-L305)

![output.py 红框标出第 302 至 305 行，调度结果中以请求编号索引媒体编号](plates/code-11-output-298.png)

<details>
<summary>展开源码 · 调度结果中以请求编号索引媒体编号</summary>

```python
# req_id -> spec_token_ids
# If a request does not have any spec decode tokens, it will not be
# included in the dictionary.
scheduled_spec_decode_tokens: dict[str, list[int]]
# req_id -> encoder input indices that need processing.
# E.g., if a request has [0, 1], it could mean the vision encoder needs
# to process that the request's 0-th and 1-th images in the current step.
scheduled_encoder_inputs: dict[str, list[int]]
```

</details>

红框里的 `scheduled_encoder_inputs` 是一张表。键是请求编号，值是这轮要交给编码器的媒体编号列表。如果 B 只有这一张未编码的图片，表里可以出现 `{"B": [0]}`。这里的 0 表示第 1 张图，与它从提示词的第 3 位开始无关。

第一轮，表里有图片 0，执行器算出八行。第二轮，只要这份结果仍可用，调度器就可以省去图片 0。执行器照常根据 `B[5:12]` 取回后六行。

<details>
<summary>源码对照 · 编码预算、图片编号和执行器缓存</summary>

[vLLM · scheduler.py 第 2644–2655 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/scheduler.py#L2644-L2655)

![scheduler.py 红框标出第 2644 至 2647 行，扣减编码器预算并加入媒体编号](plates/code-11-scheduler-2644.png)

<details>
<summary>展开源码 · 扣减编码器预算并加入媒体编号</summary>

```python
    num_embeds_to_schedule += num_encoder_embeds
    encoder_compute_budget -= num_encoder_embeds
    mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
    encoder_inputs_to_schedule.append(i)

return (
    encoder_inputs_to_schedule,
    num_new_tokens,
    encoder_compute_budget,
    external_load_encoder_input,
    duplicate_encoder_inputs,
)
```

</details>

[调度器先查本轮覆盖的媒体](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/scheduler.py#L2452-L2481)，再检查[重复项和已有缓存](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/scheduler.py#L2522-L2566)，并判断[编码预算与缓存空间](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/scheduler.py#L2607-L2635)。走到红框时，第 2645 行扣去这张图所需的编码预算，第 2647 行把图片编号加入清单。

第一次只读「始、甲」的例子中，语言模型读五个位置，图片占其中两个。若要新编码这张图，编码器按完整的八个向量位置扣预算。这里的 **5、2、8** 分别回答了本轮输入长度、图片在本轮占几位、整张图要产出几行。开启 [禁止切分多模态输入的选项](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/scheduler.py#L2500-L2519) 时，调度器可以先停在图片前，本例的两轮边界也就变了。

[vLLM · interface.py 第 217–230 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/model_states/interface.py#L217-L230)

![interface.py 红框标出第 229 至 230 行，按标识保存编码结果](plates/code-11-interface-217.png)

<details>
<summary>展开源码 · 按标识保存编码结果</summary>

```python
mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
    scheduled_encoder_inputs
)
if mm_kwargs:
    with (
        self.encoder_runner.timed_encoder_operation(
            scheduled_encoder_inputs.keys()
        ),
        get_ec_transfer().time_encoder_forward()
        if has_ec_transfer()
        else nullcontext(),
    ):
        encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
    self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

</details>

清单到达执行器后，[按请求和图片编号取出数据](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/mm/encoder_runner.py#L83-L111)。第 229 行运行编码器，第 230 行把结果和媒体标识逐一配对，存入 `encoder_outputs`。调度器侧的 [EncoderCacheManager](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/encoder_cache_manager.py#L204-L254) 管引用和容量，执行器这里才持有真正的向量。

</details>

<details>
<summary>从 Ascend 的模型执行器跟到 vLLM 公共代码</summary>

[模型执行入口](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/model_runner.py#L2256-L2267) 把清单传给 `prepare_inputs_embeds`。[AscendModelState](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/worker/v2/model_states/default.py#L484-L506) 会先传递补齐后的批长，并处理本地没有有效 token 的并行情形。普通非空批在最后一行调用父类。[父类第 177 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/model_states/default.py#L170-L200) 执行编码，第 191 行收集本轮要用的行，然后才组装输入。

这也是这里会链接到 vLLM 的 `worker/gpu` 目录的原因。Ascend 的实现沿用了这些接口，实际算子仍运行在 NPU 上。

</details>

从这两个入口还可以看出排查方向的区别。假如一批图文请求在送到视觉网络前就被推迟，在 vLLM 里可以先看[编码预算不足时如何缩短本轮输入](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/scheduler.py#L2607-L2633)。在这里的 SGLang 路径上，要先分清[请求有没有被编入这一批](https://github.com/AkiYangDev/sglang/issues/59)，以及编入后是否在模型内找到了可用的图像行。这两件事分别发生在调度器和模型里。

## 3. 四个内容格、两个换行和两个边界

视觉网络先让同一张图里的小块相互参考，得到带上下文的特征。投影层（代码里叫 `aligner`）再把它们整理成语言模型能接收的宽度。例子里的甲、乙、丙、丁来自这里。剩下的四行是训练得到的边界与换行向量。

[SGLang · vision_inputs.py 第 24–35 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L24-L35)

![vision_inputs.py 红框标出第 33 至 35 行，逐行补换行向量再补首尾](plates/code-11-vision_inputs-24.png)

<details>
<summary>展开源码 · 逐行补换行向量再补首尾</summary>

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

SGLang 第 33 行把特征排回网格。第 34 行给每一行的右边接一个换行向量，得到两行三列。第 35 行按行展平成六行，再在头尾各接一行。可以对照 [投影层的输出和网格计算](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L55-L65) 看传入的高度、宽度。

[vLLM Ascend · vl_model.py 第 180–187 行](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L180-L187)

![vl_model.py 红框标出第 183 至 186 行，用四种位置类型填满图像段](plates/code-11-vl_model-180.png)

<details>
<summary>展开源码 · 用四种位置类型填满图像段</summary>

```python
types = types.to(image_embeds.device)
span = image_embeds.new_empty(types.numel(), image_embeds.shape[-1])
dtype = image_embeds.dtype
span[types == IMAGE_START] = self.image_start.to(dtype)
span[types == IMAGE_END] = self.image_end.to(dtype)
span[types == IMAGE_NEW_LINE] = self.image_newline.to(dtype)
span[types == IMAGE] = image_embeds
return span
```

</details>

vLLM Ascend 先按 `types` 的总长度留出八行，分别填入起点、终点、换行和图像内容。第 186 行只写甲、乙、丙、丁。两边到这里都已经做好了一张图的完整向量，后面的分块逻辑可以直接取行。

### 多张图片共用一次视觉计算

把猫图和狗图合在一起算，可以少发起一些算子调用。两图的视觉注意力仍然各算各的。比如两张图分别有 6、4 个 patch，拼在一起有 10 个，分界点为 6 和 10。只把两个数组连接起来而丢掉分界，猫图的特征就可能读到狗图的内容。

<details>
<summary>SGLang 按网格分组，再按每张图的 patch 数拆开</summary>

[SGLang · vision_inputs.py 第 67–77 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L67-L77)

![vision_inputs.py 红框标出第 68 至 73 行，按组选择单图执行或多图打包](plates/code-11-vision_inputs-67.png)

<details>
<summary>展开源码 · 按组选择单图执行或多图打包</summary>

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
    del outputs
```

</details>

第 68 行的 [prepare_image_groups](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L563-L580) 检查设备、数据类型和打包条件。[分组代码](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision.py#L524-L546) 还看累计 patch 数与注意力的对齐方式。源码注释记录了一个数值原因，某些对齐和未对齐的序列混在一起会改变 BF16 结果。

第 73 行的 [forward_packed](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L268-L307) 分别为每张图准备位置坐标，把累计终点传给注意力。网络返回后先按 patch 数拆回每张图，再逐图投影、补上边界。相邻两图的边缘不会共用同一个投影网格。

</details>

<details>
<summary>vLLM Ascend 在投影后按每张图的特征行数拆开</summary>

[vLLM Ascend · vl_model.py 第 204–214 行](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L204-L214)

![vl_model.py 红框标出第 208 至 213 行，多图一起编码后按投影行数拆开](plates/code-11-vl_model-204.png)

<details>
<summary>展开源码 · 多图一起编码后按投影行数拆开</summary>

```python
if len(grids) == 1:
    h, w = grids[0]
    image_rows = (self._encode_image(patches.to(self.aligner.w1.weight.dtype), h, w),)
else:
    # Upstream encode_images() gates packing on FLASH_ATTN, but Ascend
    # can report TORCH_SDPA while its custom FIA op supports cu_seqlens.
    # Reuse the graph mixin's eager packed forward for the whole batch.
    r = self.aligner.downsample_ratio
    row_sizes = [-(-h // r) * -(-w // r) for h, w in grids]
    image_rows = self.encoder_eager_forward({"patches": patches, "vit_grid": grids}).split(row_sizes)
```

</details>

vLLM 执行器[按模态组织输入](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/mm/encoder_runner.py#L187-L210)。当一个批次的多张图来到这里，第 212 行用每张图的高宽分别除以下采样倍率并向上取整，再相乘。第 213 行用这个结果拆开投影后的特征。注意力层[接收累计序列长度](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vision.py#L51-L64)。随后[逐图补边界](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L215-L222)，得到独立的缓存项。

对照两份代码时，SGLang 这里拆的是投影前的 patch，vLLM Ascend 这里拆的是投影后的网格。两边的 `split` 参数本来就可能不同。

</details>

### 同一张猫图出现两次

输入「猫、狗、猫」，语言模型需要按顺序读 `206 + 210 + 206 = 622` 行图片内容。前后两段猫图即使取自同一份结果，也得写两次。

能否共用结果，还要看图片的标识。SGLang 的[批内去重](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L628-L665) 比较缓存键和预期行数。vLLM 这次关了处理器缓存和前缀复用，客户端也没指定媒体标识。在这组条件下，[渲染器按请求、模态和图片序号生成标识](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/renderers/base.py#L1123-L1142)。第 0 张和第 2 张照片即便字节相同，也会得到不同标识。

因此，读性能记录时要分清三项计数。用户交了三张图，执行器实际新算的图片数取决于去重与缓存，设备上发起的注意力次数还取决于多图打包。第 5 节的采集只有单图，无法用来统计这组三图的编码次数。

## 4. 同一行向量在图片、请求和批次里的三个下标

第二轮读 `B[5:12]`，已经越过图片的「始、甲」。假设这一批前面还有一条纯文本请求 A，占三行。下图蓝底标出 B 的六行图片内容。此处的「文」代表一个文本位置。

![图片内部第 2 至 7 行，对应请求 B 第 5 至 10 位。前面有三行文本，写入本轮矩阵的第 3 至 8 行。](plates/arch-rows.png)

| 坐标 | 范围 | 第一行的含义 |
| --- | --- | --- |
| 图内 | `[2:8]` | 乙是图内第 2 行 |
| 请求 B | `[5:11]` | 乙在提示词的第 5 位 |
| 本轮输入矩阵 | `[3:9]` | A 占了前三行，乙落在第 3 行 |

读这张表可以从左到右跟住「乙」。它前面已经用掉「始、甲」，所以图内下标是 2。把图片前面的三个文字算进去，请求内下标就是 5。这轮 B 从下标 5 开始，乙正好排第一。批里先排了 A 的三行，乙最终写到批内下标 3。

再核对右端。`[3:9]` 只写下标 3 到 8，正好六行。下标 9 已经是 B 末尾的文字。若多写一行，即使图像向量算得完全正确，提问本身也被改了。

把同一张图换到批首再算一遍。假如 A 排到了 B 后面，乙仍是图内第 2 行、请求第 5 位，却会移动到批内第 0 行。**这三个坐标中，只有批内行号随组批顺序变化。**

### SGLang 直接给出目标起点和行数

<details>
<summary>源码对照 · 纯文本请求也占据批内行号</summary>

[SGLang · vision_inputs.py 第 156–169 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L156-L169)

![vision_inputs.py 红框标出第 165 至 168 行，把请求内位置换算成批内行号](plates/code-11-vision_inputs-156.png)

<details>
<summary>展开源码 · 把请求内位置换算成批内行号</summary>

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

第 161 行把各请求本轮长度 `[3, 7]` 累加成 `[0, 3, 10]`。B 从第 3 行开始。虽然 A 没有图片，它的三行也得算进去。

[图内切片](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/mm_schedule.py#L323-L337) 的左端为 `max(3, 5) − 3 = 2`，右端为 `min(10 + 1, 12) − 3 = 8`。第 167 行再算这段图距离本轮 B 开头有多远，`max(3 − 5, 0) = 0`。第 168 行加上 B 的批内起点 3，目标就是第 3 行。

</details>

SGLang 累加每条请求在本轮的长度。A 占三行，B 读到的第一项就是乙，目标起点为 3，接下来连续写六行。

[SGLang · vision_inputs.py 第 190–200 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L190-L200)

![vision_inputs.py 红框标出第 195 至 198 行，一次写入一段连续的图像向量](plates/code-11-vision_inputs-190.png)

<details>
<summary>展开源码 · 一次写入一段连续的图像向量</summary>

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

第 196 行先查词表，得到这批输入的向量。第 198 行的 `narrow(0, 3, 6)` 沿第 0 维选出从第 3 行开始的六行，再用 `copy_` 写入。第 190 行的 `None` 表示固定布局路径不适用，要交给通用实现。空列表则说明这一轮没有相交的图片，后续可以直接用文本编号。

### vLLM 先收集向量，再标记写入位置

<details>
<summary>源码对照 · 从整张图片里截出第 2 到第 7 行</summary>

[vLLM · encoder_runner.py 第 286–298 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/mm/encoder_runner.py#L286-L298)

![encoder_runner.py 红框标出第 296 至 297 行，把本轮输入范围换算到图内行号](plates/code-11-encoder_runner-286.png)

<details>
<summary>展开源码 · 把本轮输入范围换算到图内行号</summary>

```python
mm_features = self.encoder_cache.mm_features[req_id]
lo, hi = get_mm_features_in_window(
    mm_features, start=cur_query_start, end=cur_query_end
)
for idx in range(lo, hi):
    mm_feature = mm_features[idx]
    pos_info = mm_feature.mm_position
    start_pos = pos_info.offset
    num_encoder_tokens = pos_info.length

    start_idx = max(cur_query_start - start_pos, 0)
    end_idx = min(cur_query_end - start_pos, num_encoder_tokens)
    assert start_idx < end_idx
```

</details>

第 296、297 行得到 `start_idx = max(5 − 3, 0) = 2`，`end_idx = min(12 − 3, 8) = 8`。执行器按媒体标识[取出编码结果](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/mm/encoder_runner.py#L307-L321)。如果一类模型只给部分占位符提供向量，还要根据 `is_embed` 换算有效行号。这里的八个位置全都有向量。

</details>

vLLM 收集乙到末尾这六行，同时准备一个和本批输入等长的布尔数组。这个数组叫掩码，1 表示这里要写图像向量，0 表示保留文本。

[vLLM · encoder_runner.py 第 317–335 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/mm/encoder_runner.py#L317-L335)

![encoder_runner.py 红框标出第 330 至 333 行，标记本轮需要写入的行并按序收集向量](plates/code-11-encoder_runner-317.png)

<details>
<summary>展开源码 · 标记本轮需要写入的行并按序收集向量</summary>

```python
        if (is_embed := pos_info.is_embed) is not None:
            is_embed = is_embed[start_idx:end_idx]
            mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
        else:
            mm_embeds_item = encoder_output[start_idx:end_idx]

        req_start_pos = int(query_start_loc[i]) + start_pos - cur_query_start
        # Attach modality and placement for the Omni interleaved merge.
        set_mm_embedding_modality(
            mm_embeds_item,
            mm_feature.modality,
            (req_start_pos + start_idx, req_start_pos + end_idx, is_embed),
        )
        is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] |= (
            True if is_embed is None else is_embed
        )
        mm_embeds.append(mm_embeds_item)

return mm_embeds, is_mm_embed
```

</details>

第 323 行把三个数字放在一起。B 在批内从第 3 行开始，图在 B 里从第 3 位开始，本轮跳过了 B 的前 5 位。按这个顺序算，`req_start_pos = 3 + 3 − 5 = 1`。这个 1 是换算坐标的基数。再加上图内起止行 `[2:8]`，红框里标记的范围就是 `[3:9]`。把这一批的布尔掩码写成 0 和 1，刚好能看出三段。

```text
批内行号     0 1 2   3 4 5 6 7 8   9
需要写图     0 0 0   1 1 1 1 1 1   0
内容         A A A   乙 换 丙 丁 换 末   文
```

<details>
<summary>从 vLLM Ascend 的模型封装跟到最后一次赋值</summary>

[vLLM Ascend · vl_model.py 第 246–254 行](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L246-L254)

![vl_model.py 红框标出第 250 至 254 行，将图像向量和掩码交给合并函数](plates/code-11-vl_model-246.png)

<details>
<summary>展开源码 · 将图像向量和掩码交给合并函数</summary>

```python
embedding_ids = input_ids
inputs_embeds = self.language_model.embed_input_ids(embedding_ids)
if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
    return inputs_embeds
return _merge_multimodal_embeddings(
    inputs_embeds=inputs_embeds,
    multimodal_embeddings=multimodal_embeddings,
    is_multimodal=is_multimodal,
)
```

</details>

第 247 行取得词表向量，第 250 行把它、收集好的图像向量和位置掩码交给公共函数。

[vLLM · utils.py 第 826–835 行](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/models/utils.py#L826-L835)

![utils.py 红框标出第 832 至 834 行，在词表向量中写入图像内容](plates/code-11-utils-826.png)

<details>
<summary>展开源码 · 在词表向量中写入图像内容</summary>

```python
if len(multimodal_embeddings) == 0:
    return inputs_embeds

mm_embeds_flat = _flatten_embeddings(multimodal_embeddings)
input_dtype = inputs_embeds.dtype

try:
    # If is_multimodal is on CPU this avoids a D2H sync
    inputs_embeds[is_multimodal] = mm_embeds_flat.to(dtype=input_dtype)
except RuntimeError as e:
```

</details>

第 829 行把各段向量按顺序展开，第 834 行一次写到掩码选中的位置。在这版 [EncoderRunner](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/worker/gpu/mm/encoder_runner.py#L255-L260) 里，布尔掩码建在 CPU。单凭这行索引语法，无法判断设备同步次数或哪边更快。

</details>

连续写入需要预先知道每段的起点和长度，适合这里一张图占连续一段的布局。掩码能描述一段里夹着不该改动的位置，代价是准备标记并确保收集顺序与标记顺序一致。两种写法都可能出现**总行数正确，内容顺序错误**。

<details>
<summary>图像向量写入后，模型还要用到原始编号</summary>

图像行已经写好，V4.1 仍要区分文本和图片。SGLang [保留调度器的哈希编号，另建模型用的编号](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L172-L188)。vLLM Ascend [声明需要原始 token](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L63-L68)，在 [forward](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/deepseek_v41/vl_model.py#L315-L329) 中同时传入编号和向量。模型还用编号决定哪些位置参与 Engram 的文本历史处理，以及哪些位置走视觉专家路由。

接下来语言模型读完这段输入，把注意力需要的键和值留在 KV 缓存里，生成首个输出，再逐步续写。这里的 KV 对应整段上下文。前面按图保存的八行向量，只对应那一张图片。两者的复用条件不同，详见[多模态缓存](https://github.com/AkiYangDev/sglang/issues/58)。

</details>

### 交换图片后的实际回答

八卡实验在计时之外还单独做了顺序检查。下面摘的是接口返回的原文。每种输入各取一条，SGLang 两组在这五项上回答相同。

| 按顺序发出的图片 | SGLang | vLLM Ascend |
| --- | --- | --- |
| 猫、狗 | cat, dog | cat, dog |
| 狗、猫 | dog, cat | dog, cat |
| 猫、狗、猫 | cat, dog, cat | cat, dog, cat |
| 红、绿、蓝 | red, green, blue | red, green, blue |
| 蓝、绿、红 | blue, green, **green** | blue, green, **blue** |

最后一行的第三张图是红色，两边都答错了，错成的颜色却不同。前面几行能说明这几条请求保住了动物顺序。要定位最后一行，下一步可以把红图单独编码，再把它放到第三位，比较**同一框架内**投影后的红图向量、拼回输入矩阵后的对应行。哪一步开始不一致，就从那一步查起。仅凭这两条回答还分不清是预处理、向量拼接、后续计算还是模型识别造成的。

[输入与问题](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L22-L50) · [默认组原始记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-check.jsonl) · [调整组原始记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-check.jsonl) · [vLLM Ascend 原始记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vl-check.jsonl)

## 5. 在 MindStudio 中区分视觉计算和图像写入

回到开头的猫图。性能测试要求模型用英文描述画面，图片和提示词共 228 个输入位置。两套服务先后独占同一台八卡 Ascend 950DT。单独采集时，并发发出 8 条请求，每条只生成 2 个 token。以下看第 0 个工作进程（rank 0）的记录。

### 视觉网络输出到语言模型输入

先找视觉注意力算子 `FusedInferAttentionScore`，简称 FIA。三份记录里都能找到 32 次视觉 FIA，输入形状中都有 `1564,16,64`。第一个数就是那张猫图的 **34 × 46 个小块**。再往后找输出为 `[192, 5120]` 的最后一个矩阵乘法，视觉内容向量到这里已经算好。

从这个位置往后，按第 3 节和第 4 节的顺序看，有两次不同的写入。

**第一次，拼出 206 行的图片段。** SGLang 给每排补一列换行，得到 `12 × 17 = 204` 行，再把开头、内容和结尾拼成 `1 + 204 + 1` 行。vLLM Ascend 预留了 206 行，依次写入 1 行开头、1 行结尾、12 行换行、192 行内容。

**第二次，把图片放回 228 行的提示词。** 两边查完词表，都有一个 228 行的输入矩阵。SGLang 的 `InplaceCopy` 拷贝连续的 206 行。vLLM Ascend 又调用了一次 `IndexPutV2`，这次把 206 行图像向量一次写回去。

在 vLLM Ascend 的设备记录中，只看算子名会看到五次相似的索引写入。看目标形状就能分开，前四次写的是 `[206, 5120]`，最后一次写的是 `[228, 5120]`。

![按最后一次投影结束对齐。SGLang 调整组和 vLLM Ascend 分别在 176.4 和 2135.7 微秒完成图像写入。主机和设备分轨显示。](plates/arch-write.png)

图中每组的零点都取最后一个投影矩阵乘法的设备结束时间，终点取 206 行图像写回提示词的设备结束时间。按原始纳秒相减，SGLang 默认组为 **155.406 µs**，调整组为 **176.387 µs**，vLLM Ascend 为 **2,135.694 µs**。每组只有这一次采样。这个间隔还包括查词表、数据搬运和等待，无法直接折算成一个算子的收益。

横条只画了与拼接、写入相关的几类主机调用。底下的竖线标出两次拼接和一次拷贝，或五次索引写入的设备结束时间。两条轨道可以重叠，空白处还有未画出的任务。

以 vLLM Ascend 最后一次写入为例，主机上的 `aten::index_put_` 持续 300.14 µs，设备上的 `IndexPutV2` 只运行了 4.743 µs。中间能找到 `NonzeroV2`，它负责找出掩码中选中的位置。**若只统计最终写入算子，就看不到准备索引和提交任务所花的时间。** 要单独估计连续写入的收益，可以在同一套实现中固定图像向量和目标位置，仅替换写入方法后重复测量。

[两条轨道的时间与张量形状](image-rows.csv) · [从原始数据库提取记录的脚本](image_rows.py)

### 视觉注意力所在的时间段

上面的写入发生在视觉网络的后面。把时间线往前移，可以看见第 1 层到第 32 层的注意力。下面两张 MindStudio 原图都显示 42 ms 的局部窗口，各自的时间原点独立。

**SGLang 调整调度组**

[MindStudio 原图](plates/arch-sg-insight.png) · [rank 0 原始 DB 和 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)

![SGLang 的 PyTorch 轨道上可以看到 EXTEND、单条请求和 228 个位置。下方选中第 16 次视觉注意力调用。](plates/arch-sg-insight.png)

先看顶部 `PyTorch` 轨道。`scheduler.run_batch` 下面有 `step[EXTEND bs=1 toks=228]`。整机同时发了八条，这个工作进程的这一批只有一条。`228` 是本轮处理的输入位置，包含提问和模板。

再看下方 `Slice Detail`。选中的是第 16 次 `npu::npu_fused_infer_attention_score`，主机调用的 `Wall Duration` 为 **62.35 µs**。切到设备任务表，按时间顺序数到第 16 个同名视觉注意力计算任务，持续 **59.709 µs**。这两个数对应不同轨道，主机和设备可以重叠执行。

**vLLM Ascend**

[MindStudio 原图](plates/arch-vl-insight.png) · [rank 0 原始 DB 和 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vl-r0.zip)

![vLLM Ascend 相同宽度的窗口，下方同样选中第 16 次视觉注意力的主机调用。](plates/arch-vl-insight.png)

这边没有 SGLang 的 `step[EXTEND]` 标签。沿着 `PyTorch` 轨道找到同样的 API，核对下方的名称和调用顺序。第 16 次主机调用为 **73.95 µs**，设备侧第 16 次计算为 **60.218 µs**。两次设备计算只差约 0.51 µs。要找出肉眼看到的整段疏密差异，还得把前后各层之间的任务一起量进去。

### 32 次注意力之间的时间

下面从第一次视觉 FIA 开始，到第 32 次结束。三条横带按同一个毫秒刻度绘制，每个任务的位置来自原始 DB。上一张写入图里的工作发生在这个窗口之后。

![rank 0 设备任务实测。三组的 FIA 累计接近 1.94 毫秒，从首次开始到末次结束为 12.042、12.620 和 20.586 毫秒。](plates/arch-tasks.png)

下表取 rank 0，单位为毫秒。SGLang 两组只调整了调度设置，具体配置见下一节。

| 指标 | SGLang 默认 | SGLang 调整 | vLLM Ascend |
| --- | ---: | ---: | ---: |
| FIA 累计 | 1.936 | 1.939 | 1.931 |
| 首尾跨度 | 12.042 | 12.620 | 20.586 |
| 计算覆盖 | 8.024 | 8.170 | 8.849 |
| 未覆盖 | 4.018 | 4.451 | 11.737 |

以调整调度的 SGLang 和 vLLM Ascend 为例，两条横带相差 **7.966 ms**。其中，计算任务覆盖的时间差约 0.679 ms，其余 **7.287 ms** 来自没有被这些计算任务覆盖的区间。FIA 本身已经算在覆盖时间里，不要再加一遍。

这里把所有与窗口相交的计算任务裁到边界内，重叠的部分只算一次。两组分别有 404 和 590 条计算任务。[按算子名统计](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vision-stats.json)还能看到，vLLM Ascend 这条记录里有 31 次旋转位置编码、62 次类型转换等，SGLang 则出现了 `_split_rotary_kernel` 等融合实现。

**白色区域只能说明查询到的计算任务没有覆盖这段时间。** 要分辨是主机提交晚了、数据搬运还是流之间在等待，需要继续对齐 CANN、拷贝和流依赖。这个窗口也漏掉了第一层 FIA 前面的投影和最后一层 FIA 后面的计算，更早的 JPEG 解码也在窗外。用它比较视觉网络内部的执行节奏合适，拿它当整张图片的处理时间会漏算。

## 6. 用户等到第一段文字的时间

并发 8 的单图测试里，SGLang 默认组在设备上那段视觉注意力的首尾跨度为 12.042 ms，vLLM Ascend 为 20.586 ms。可到了客户端，默认组反而晚了约 24 ms 才看到正文。要解释这个先后顺序，得把两次测量的边界放在一起看。

| 记录 | 起止点和样本 |
| --- | --- |
| 第 5 节的采集 | rank 0 上一条记录，从第一层视觉注意力开始到最后一层注意力结束。每条请求只生成 2 个 token |
| 本节的正式压测 | 客户端发出请求至收到首段正文，包含图片解析、排队、视觉编码、语言模型预填充和返回。每条生成 16 个 token |

两次测量来自不同批次，不能从客户端的中位数里减去一条设备记录来估算排队时间。

正式测试关闭性能采集。客户端提前准备好图片和请求体，从发起 POST 开始计时，收到第一段非空的 `delta.content` 时记下首段延迟（TTFT）。一段文字可能包含多个 token。

先看并发 8 的单图 JPEG。每组 64 条请求，合并两轮样本后计算中位数和第 95 百分位。P95 对应从快到慢排在第 61 位的请求。TPOT 是首段之后平均每个输出 token 的用时。

| 指标 | SGLang 默认 | SGLang 调整 | vLLM Ascend |
| --- | ---: | ---: | ---: |
| TTFT P50，ms | 526.39 | **240.43** | 502.64 |
| TTFT P95，ms | 593.42 | **253.89** | 570.53 |
| TPOT P50，ms | 130.56 | 142.02 | 221.88 |
| 请求全程 P50，ms | 2458.86 | 2370.18 | 3824.09 |
| 整机输出，token/s | 52.16 | 54.03 | 33.25 |

看表中第一行。默认组比 vLLM Ascend 晚 **23.75 ms** 收到首段。同一份 SGLang 代码，只改两项调度设置，首段中位数就比默认组提前 **285.96 ms**。再看 TPOT 那一行，首段之后每个 token 的平均耗时却从 130.56 ms 增加到了 142.02 ms。

- `--enable-prefill-delayer` 让多个数据并行进程协商启动预填充的时机。各进程接收图片的速度可能不同，部分进程可以短暂等待其他进程。
- `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` 改变预填充之后的处理顺序。先处理刚得到的结果，再提交下一批。

从 [rank 0 的主机调用顺序](https://github.com/AkiYangDev/sglang/issues/59) 看，默认组在提交完图文批后先提交了续写批，过了 150.37 ms 才开始处理图文结果。调整组等了 1.31 ms 就开始处理。这里量的是一次采集里两次主机调用之间的间隔。正式测试的 285.96 ms 是两组客户端中位数之差，两者不能直接相减。

对只开一个会话的用户，结论还要换个角度看。单图并发 1 时，调整后首段从 327.80 ms 提前到 286.29 ms，但读完整个回答从 2043.85 ms 延长到 2207.03 ms。首段之后的平均每 token 时间从 114.38 ms 增到 128.21 ms。对连续阅读和批量处理，这部分差别也值得保留。

<details>
<summary>十组输入的首段延迟、版本和测试条件</summary>

下表第一列括号里是输入位置数，后三列为 TTFT P50，单位 ms。默认和调整两列对应 SGLang。C1 表示同时保持 1 条请求，C8 表示 8 条。每个客户端收到上一条完整响应后再发下一条，没有额外限速。

| 输入（位置数） | 默认 | 调整 | vLLM Ascend |
| --- | ---: | ---: | ---: |
| 单图 C1（228） | 327.80 | 286.29 | 410.74 |
| 三小图 C1（646） | 340.37 | 290.60 | 424.77 |
| 大图 C1（1012） | 414.94 | 368.11 | 472.88 |
| 混合三图 C1（2194） | 556.88 | 501.78 | 576.86 |
| 单图 C8（228） | 526.39 | 240.43 | 502.64 |
| 三小图 C8（646） | 573.10 | 274.62 | 624.59 |
| 大图 C8（1012） | 702.73 | 355.82 | 600.43 |
| 混合三图 C8（2194） | 1027.75 | 570.46 | 1197.52 |
| 单图 PNG C8（228） | 527.97 | 242.78 | 562.94 |
| 大图 PNG C8（1012） | 714.62 | 373.33 | 765.74 |

每套配置 400 条正式请求，三组共 1,200 条，失败 0 条。JPEG 的 C1 每种输入 20 条，C8 每种两轮、每轮 32 条。两种 PNG 各 32 条。三小图的顺序为猫、狗、猫，大图为 2400 × 1700，混合三图为大猫、竖版狗、宽版狗。

- SGLang [98dcd6e](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a)，配套 [sgl-kernel-npu fed157c](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)。两组使用相同代码与视觉算子，只有上面两项调度设置一起变化。
- vLLM Ascend [cf929ec](https://github.com/vllm-project/vllm-ascend/commit/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a)，配套 vLLM [a29e776](https://github.com/vllm-project/vllm/commit/a29e776ce1705c3976f375441aec6cb2afed8f1f)。两边都使用同一份 DeepSeek V4.1 Flash 1214 原始权重与 CANN 9.3.0.P036 B226。
- 注意力为 DP8 × TP1，即八组分别接收请求，每组内的注意力不拆卡。专家按 EP8 分布在八张卡上。这轮没有把一张图片拆给八张卡。上下文上限 8192，每组预填充预算 4096，最多 16 个并行请求。
- 两边都用 eager 执行，温度 0，关闭思考、投机解码、前缀复用和图片处理器缓存。SGLang 另关闭图像 embedding 缓存。vLLM 的 `--mm-processor-cache-gb 0` 控制处理器缓存，执行器仍有第 2 节的编码结果管理。没有假定两边内部缓存行为完全一致。
- 同机本地流式 HTTP，三套服务顺序独占设备。SGLang 用 8 个 tokenizer worker，vLLM 用 8 个 API server。两类进程职责、Pillow 版本和底层实现不同。TPOT 用末段和首段的到达时间差除以 15。全程计到流结束。输出吞吐用总输出 token 数除以各轮正式计时秒数之和。

[原始请求与环境](https://github.com/AkiYangDev/sglang/tree/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/) · [客户端计时](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L98-L149) · [完整指标](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/summary.json) · [三组启动脚本和独立复算方法](https://github.com/AkiYangDev/sglang/issues/50)

</details>

## 7. 两套服务的逐项核对与复算

遇到同一组图片在两边表现不同，可以先保存一条请求的图片顺序、网格、图片起点和长度。等这些能逐项对上，再看设备时间。

| 现象 | 先核对的内容 |
| --- | --- |
| 同一张图的输入长度不同 | 固定聊天模板，分别记下 ViT 网格和投影后网格。用投影后的高宽复算换行与边界。 |
| 第二个分块开头错一行 | 对照 SGLang 的含末位区间与 vLLM 的起点加长度。第一轮和第二轮拼起来，应当恰好还原一次完整图像段。 |
| 单条正常，和纯文本混排后出错 | 把纯文本放在图文请求前后各跑一次。检查 `bases` 和 `query_start_loc`，确认图片目标行跟着批内顺序移动。 |
| 重复图片时顺序异常 | 用猫、狗、猫和狗、猫、猫对照。分开记录编码的媒体标识与每次写入的位置，检查同一份猫图是否被正确放回两处。 |
| 视觉算子接近，首段相差很大 | 分别标记图片就绪、预填充提交、结果处理、首段到达。先找时间差出现在哪一段，再决定看调度器还是算子。 |

<details>
<summary>复算位置、视觉注意力和图像写入时间</summary>

解压文末的系列包后，在 `10-architecture.md` 所在目录打开终端。以下两条命令只用 Python 3.10 以上的标准库，无需模型和 NPU。

```bash
python compare_vision.py
python image_rows.py
```

第一条命令的首行应为 `B[5:12] packed: ...2|34|E.`。点号代表文本，1、2、3、4 依次代表甲乙丙丁，竖线是换行，E 是图像结束。脚本检查这条十二位置示例的全部 78 种非空连续分块。它验证位置换算，不运行模型。

[第一个脚本](compare_vision.py)还会用[视觉任务明细](vision-tasks.csv)复算 FIA 累计和首尾跨度。[第二个脚本](image_rows.py)读取[写入明细](image-rows.csv)，输出三组从投影结束到图像写入结束的微秒数，以及五次索引赋值的来源和目标形状。两份 CSV 的零点不同，前者以第一次视觉 FIA 的开始时刻为零，后者以最后一次视觉 FIA 的结束时刻为零。复算写入区间时，脚本再把最后一次投影结束的时刻对齐到零。

如果要核对原始采集，把 [SGLang 默认组](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-r0.zip)、[SGLang 调整组](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)、[vLLM Ascend](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vl-r0.zip) 和 [vision_trace.py](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/vision_trace.py) 下载到这个目录。三个 ZIP 保持原名，无需解压。

```bash
python image_rows.py .
python vision_trace.py
```

第一条会从三个库中重新读取记录，逐行比对 104 条数据。第二条会列出三个窗口的算子计数和覆盖时间。

</details>

本文沿用这组八卡实验的固定提交和原始记录。代码截图来自对应的 GitHub 源码页，红框为阅读标记。两张 MindStudio 截图保留原图，写入时序和视觉注意力时间线从同一批采集库绘制。
