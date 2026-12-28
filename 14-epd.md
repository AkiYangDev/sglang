# 多模态推理中的 Encoder、Prefill 与 Decode 分离

用户上传两张照片。第一张是仪表盘近照，第二张是整排仪表。用户希望先读出近照里的数值，再读出全景图最右侧的数值。

服务把两张照片分给两个视觉编码器。全景图先算完，近照还在排队。这时就有了第一次交接。**交给语言模型的两份结果必须按上传顺序排列。** 这两张照片各有 256 行特征，哪怕把它们互换，行数仍然完全正确。

等模型把问题和两张图一起读完，已经选出了回答的第一个 token。接下来还要把这个编号和读过的上下文交给负责续写的服务。客户端收到的第一段正文从这里返回。

视觉编码、预填充、逐步生成分别交给独立的服务，就是本文讨论的 EPD 分离。下面沿用 [SGLang 的 HTTP 部署示例](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/docs/docs/advanced_features/epd_disaggregation.mdx#L203-L238)，模型为 Qwen3-VL-8B-Instruct，两个视觉服务、一个预填充服务、一个生成服务。源码截图取自 [SGLang 提交 `f85f186`](https://github.com/sgl-project/sglang/commit/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6)，红框标出正文讲到的行。

下文有三类数字。图片尺寸和提示词长度用于手算，数据量按模型配置推导。第 6 节的时间线是计时示例。第 8 节是本机 CPU 实验，用两组有标记的数检验乱序到达和人为错放两种情况。

## 1. 一条请求经过的三个阶段

可以把 token 暂时理解成模型读写的一小段文字。它可能是一个字，也可能是半个词。图片进入语言模型时同样要占位置，不过这些位置上填的是视觉向量，也就是一排排描述图像内容的数字。

- **Encoder（E，视觉编码）** 处理图片。它把像素切成小块，结合周围内容提取特征，再把相邻小块合并。它还要告诉下游，这些小块原来排成几行几列。
- **Prefill（P，预填充）** 把图和问题放回用户给出的顺序，一起读完。每一层注意力都会留下后面能复用的两组数据，叫 Key 和 Value，合称 KV。读到输入末尾，模型已经能给出下一个 token 的概率，P 据此选出第一个输出。
- **Decode（D，逐步生成）** 拿到输入的 KV 和第一个输出编号。它把这个编号送进模型，利用已有的 KV 算出第二个输出，接着重复这个过程。输入里的照片无须每生成一个字就重算一遍。

![路由器分别联系 P 和 D，P 分图给 E，D 告知写入位置，P 交付 KV 和首个输出](plates/epd-route.png)

图中指向 P 的两条回传箭头用途不同。E 回给 P 的是提取好的图片特征。D 回给 P 的虚线相当于一份接收地址清单，说明这条请求的数据可以写到哪些位置。D 可以在 P 还没算完时就准备这份清单。

这三段计算对服务的要求不同。E 适合把多张图放在一起算，P 面对的输入有时只有几十个位置，有时长达几万。D 每轮只给每个会话续写很少的内容，却要频繁执行。三段共用设备时，一批大图或一段很长的输入就可能让正在输出的会话停顿。分开部署可以给 D 留出独立的计算资源，代价是要把两次交接的数据搬过去。

### 启动参数里的分工

下面只摘出决定分工的参数。完整命令见[官方示例](https://docs.sglang.io/docs/advanced_features/epd_disaggregation)，各进程的设备和端口需要按实际部署分配。

| 进程 | 在示例里找这几项 |
| --- | --- |
| 两个 E | 各自用 `--encoder-only`，监听不同端口 |
| P | `--disaggregation-mode prefill` 和 `--language-only`，通过 `--encoder-urls` 指向两个 E |
| D | `--disaggregation-mode decode` |
| 路由器 | `--no-tokenizer`，`--worker-urls` 填 P 和 D 的地址 |

这个例子由 P 选 E，因此路由器的列表里只出现 P 和 D。E 和 P 两边都选了 `--encoder-transfer-backend zmq_to_scheduler`，视觉特征交给 P 侧的调度器接收。换成 `zmq_to_tokenizer`，接收点就移到了负责处理输入的进程。ZMQ 是一套进程间收发消息的工具，后面用它在本机复现两张图乱序到达的情况。P 与 D 传 KV 用另一套传输配置，排查时要分别核对。

<details>
<summary>路由器源码 · 一次聊天请求对应两次下发</summary>

[SGLang · forward.rs 第 343–354 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/sgl-router/src/server/routes/chat/forward.rs#L343-L354)

![forward.rs 红框标出第 348 至 350 行，路由器启动 P 的请求](plates/code-15-forward-343.png)

<details>
<summary>展开源码 · 路由器启动 P 的请求</summary>

```rust
// In PD mode, prefill runs independently and decode supplies the client response.
let stream_abort = CancellationToken::new();
let decode_slot = (pd.is_some() && ctx.decode_gate.is_enabled() && engine_rid.is_some())
    .then(DecodeSlot::default);
let mut unanswered = ReleaseOnDrop(decode_slot.clone());
let (response_worker, response_leg, response_load_guards, prefill_task) =
    if let Some((decode, bootstrap)) = pd {
        let task = PrefillTask(Some(spawn_prefill_request(
            transport.clone(),
            ctx,
            &metrics,
            Arc::clone(&prefill),
```

</details>

红框里的 `spawn_prefill_request` 启动 P 侧任务。[构造请求时](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/sgl-router/src/server/routes/chat/preparation.rs#L1385-L1389)会写入交接所用的信息。路由器随后还要为同一条请求准备 D 侧任务，可能在这里等待准入。

[SGLang · forward.rs 第 400–417 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/sgl-router/src/server/routes/chat/forward.rs#L400-L417)

![forward.rs 红框标出第 409 至 414 行，D 提供这次请求的响应](plates/code-15-forward-400.png)

<details>
<summary>展开源码 · D 提供这次请求的响应</summary>

```rust
    let decode_leg = Leg::new(
        dp_aware,
        headers,
        &body,
        &additions,
        decode_rank,
        prefill_rank,
        pd_closed,
    );
    (
        decode,
        decode_leg,
        decode_load_guards,
        Some((task, prefill)),
    )
} else {
    (prefill, prefill_leg, prefill_load_guards, None)
};
```

</details>

把这张图第 409 行开始的返回值和上一张第 348 行的变量名按顺序对齐。`response_worker` 对应 `decode`，原先的 P 任务保存在最后一项。客户端只收到一份回答。D 也可能看到原请求里的图文信息，仅凭 D 的请求日志里出现图片字段，无法判断视觉网络跑了几次。

</details>

## 2. 发给视觉编码器的图片编号与网格

为便于查日志，给这条请求取名 `r7`。假设两个 E 各领到一张，A 是近照，B 是横拍的照片。

| 图片 | 发给 E 的子请求 | 分片编号 |
| --- | --- | --- |
| A | `r7_local_part_0` | 0 |
| B | `r7_local_part_1` | 1 |

[SGLang · receiver.py 第 2898–2918 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L2898-L2918)

![receiver.py 红框标出第 2913 至 2916 行，记录总份数和原始分片顺序](plates/code-15-receiver-2898.png)

<details>
<summary>展开源码 · 记录总份数和原始分片顺序</summary>

```python
for idx, assigned_num in enumerate(num_items_assigned_modality):
    if assigned_num == 0:
        continue
    part_idx = part_idx_offset + cum_idx
    part_req_id = create_part_req_id(req_id, part_idx)
    encode_requests.append(
        {
            "encoder_idx": idx,
            "encoder_url": effective_urls[idx],
            "mm_items": [
                _encoder_media_item(mm_item)
                for mm_item in mm_data_modality[
                    cum_num_items : cum_num_items + assigned_num
                ]
            ],
            "num_parts": total_num_parts,
            "part_idx": part_idx,
            "req_id": part_req_id,  # use part_req_id to avoid key collision
            "modality": modality.name,  # convert enum to string for json serialization
            "prefill_host": self.host,
            "embedding_port": embedding_port,
```

</details>

从第 2907 行的 `mm_items` 往下读。每个 E 拿到原列表中连续的一段，红框记录了共几份、这是第几份、这份叫什么、属于哪种媒体。**分片编号标识一份工作。** 一份里可以有多张图。一个服务没分到图时，第 2899 行会跳过它，所以不能拿服务总数代替要等的份数。

<details>
<summary>输入处理源码 · 从哪里看出这条请求还缺图片结果</summary>

[SGLang · tokenizer_manager.py 第 6553–6567 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/managers/tokenizer_manager.py#L6553-L6567)

![tokenizer_manager.py 红框标出第 6562 至 6567 行，标记还要等待外部视觉结果](plates/code-15-tokenizer_manager-6553.png)

<details>
<summary>展开源码 · 标记还要等待外部视觉结果</summary>

```python
"""Handle EPD-disaggregation mode encoding request."""
if isinstance(obj, GenerateReqInput) and obj.contains_mm_input():
    # dispatch to encoder by default
    should_dispatch = True
    if get_disagg().enable_adaptive_dispatch_to_encoder:
        should_dispatch = self._should_dispatch_to_encoder(obj)

    # Set need_wait_for_mm_inputs flag based on whether we dispatch to encoder
    # This flag will be used in _tokenize_one_request to determine processing path
    if should_dispatch:
        obj.need_wait_for_mm_inputs = True
        if get_disagg().encoder_transfer_backend in [
            "zmq_to_scheduler",
            "mooncake",
        ]:
```

</details>

这里先看请求有没有多模态输入。默认派给 E，开启自适应分发后还要再做一次选择。确定外发时才设置 `need_wait_for_mm_inputs`。[紧接着的代码](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/managers/tokenizer_manager.py#L6574-L6581)调用 `send_encode_request`。这个标记只说明后面还得等视觉结果，不能拿设置标记的时刻当作 E 开始计算的时刻。

</details>

### 两张图各占 256 个位置，行列却不同

尺寸统一用**预处理后的宽 × 高**。A 为 512 × 512，B 为 1024 × 256。按 [Qwen3-VL-8B-Instruct 配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json)，`patch_size` 为 16，每 16 × 16 个像素切出一个小块。`spatial_merge_size` 为 2，每 2 行、2 列共 4 个相邻小块再合成一个视觉位置。

|  | A 近照 | B 横拍 |
| --- | --- | --- |
| 切块后，高 × 宽 | 32 × 32 | 16 × 64 |
| 合并后，高 × 宽 | 16 × 16 | 8 × 32 |
| 送入语言模型的位置数 | 256 | 256 |

![图片合并后的网格，A 每行 16 个位置，B 每行 32 个位置](plates/epd-grid.png)

按行从左往右数，第 17 个位置在 A 已经换行，在 B 还在第一行。即使两份结果的长度相同，模型理解左右、上下关系用到的坐标也不同。

源码里的 `grid_thw` 按时间、高、宽记录**合并前**的网格。静态图片的时间维取 1，两张图分别记作 `[1, 32, 32]` 和 `[1, 16, 64]`。稍后 P 用它算出位置数量，还要把它交给[多维旋转位置编码 M-RoPE](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L674-L695)，让注意力能用到行列信息。

### 每个位置要带四组特征

一张图有 256 行特征，估算传输量还差每行的宽度。只查语言模型的 `hidden_size = 4096`，这里会少算四分之三。

[SGLang · qwen3_vl.py 第 1267–1277 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/models/qwen3_vl.py#L1267-L1277)

![qwen3_vl.py 红框标出第 1273 至 1276 行，沿列拼接主特征和中间层特征](plates/code-15-qwen3_vl-1267.png)

<details>
<summary>展开源码 · 沿列拼接主特征和中间层特征</summary>

```python
    if layer_num in self.deepstack_visual_indexes:
        deepstack_feature = self.deepstack_merger_list[num_deepstack_captured](
            x
        )
        deepstack_feature_lists.append(deepstack_feature)
        num_deepstack_captured += 1
x = self.merger(x)
hidden_states = torch.cat(
    [x] + deepstack_feature_lists, dim=1
)  # [seq_len, hidden_size * (1 + depth_of_deepstack)]
return hidden_states
```

</details>

第 1267 行在选定的视觉层取中间结果。这里用到的 DeepStack 会保留几层中间特征，供语言模型在后续层使用。这个配置的层索引为 8、16、24。最后一层合并出的主特征 `x` 放在第一组，后面再放三组中间特征。

红框的 `dim=1` 表示沿列拼接。每组都已投影到 4,096 列，拼完每行有 16,384 个数。**行数仍是 256。** 因此额外特征增加 E 到 P 的传输量，却没有把图片占用的上下文扩大四倍。

<details>
<summary>模型源码 · P 收到 16,384 列以后的拆法</summary>

[SGLang · qwen3_vl.py 第 1646–1654 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/models/qwen3_vl.py#L1646-L1654)

![qwen3_vl.py 红框标出第 1651 至 1654 行，按语言模型宽度分开主输入和中间特征](plates/code-15-qwen3_vl-1646.png)

<details>
<summary>展开源码 · 按语言模型宽度分开主输入和中间特征</summary>

```python
def separate_deepstack_embeds(self, embedding):
    assert embedding.shape[-1] % (1 + self.num_deepstack_embeddings) == 0, (
        f"hidden_state of {embedding.shape} should be divisible by ({1 + self.num_deepstack_embeddings})"
    )

    separate_index = self.config.hidden_size
    input_embeds = embedding[:, :separate_index]
    input_deepstack_embeds = embedding[:, separate_index:]
    return input_embeds, input_deepstack_embeds
```

</details>

`embedding[:, :separate_index]` 取所有行的前 4,096 列，作为主输入。剩下的 12,288 列保留给 DeepStack。可以对照[视觉网络的输出入口](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/models/qwen3_vl.py#L1695-L1716)和文末日志里的 `widths 4096 12288`。其他视觉模型是否也传中间层，要看它自己的返回值。

</details>

## 3. 第二张图先到，P 仍按原序拼接

先看 E 发回的内容，再看 P 如何把两份结果还原成一次输入。

<details>
<summary>发送和接收源码 · 一份结果里的两帧数据</summary>

[SGLang · server.py 第 2154–2166 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/server.py#L2154-L2166)

![server.py 红框标出第 2155 至 2160 行，按分片打包网格和视觉特征](plates/code-15-server-2154.png)

<details>
<summary>展开源码 · 按分片打包网格和视觉特征</summary>

```python
mm_data = EmbeddingData(
    req["req_id"],
    req["num_parts"],
    req["part_idx"],
    ctx.preprocess_result.grid_thw[item_offset:item_end],
    ctx.modality,
    embedding,
    **req_aux_data,
)
# Global-cache embeddings keep registering per /send instead.
if keep_on_gpu and not ctx.use_global_cache:
    self._register_shared_mr(mm_data, embedding)
staged_embeddings.append(mm_data)
```

</details>

`EmbeddingData` 把这份工作的编号、网格、媒体类型和特征放在一起。留意红框中间的切片 `item_offset:item_end`。E 如果一次算了多张图，发回这份结果时也得把对应的网格切出来。

在本文所选的 ZMQ 路径上，成功返回时[第一帧装元数据，第二帧装特征的原始字节](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/server.py#L1973-L2006)。接收端先读第一帧，得知第二帧应该有多少字节。

[SGLang · receiver.py 第 513–526 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L513-L526)

![receiver.py 红框标出第 517 至 522 行，检查消息帧和字节数](plates/code-15-receiver-513.png)

<details>
<summary>展开源码 · 检查消息帧和字节数</summary>

```python
@property
def embedding_nbytes(self):
    return self.shape[0] * self.shape[1] * self.dtype.itemsize

def load_zmq_embedding(self, parts) -> None:
    if len(parts) != 2:
        raise ValueError("Expected metadata and one embedding frame")
    buffer = memoryview(parts[1])
    if buffer.nbytes != self.embedding_nbytes:
        raise ValueError("Embedding size does not match metadata")
    # the result must outlive the ZMQ frame
    self.embedding = (
        torch.frombuffer(buffer, dtype=self.dtype).reshape(self.shape).clone()
    )
```

</details>

例如一张图有 256 行，每行 16,384 个 BF16 数，每个数占 2 字节。第二帧应该恰好有 8,388,608 字节。少一个数，第 521 行就能发现。后面的 `clone()` 让张量在消息缓冲区释放后仍然可用。这也说明发送时的 `copy=False` 不能用来证明整条路径都没有复制。

</details>

### 接收端按分片编号还原图片顺序

后面会看到三种编号。用 `r7` 查同一条请求，用 `part_idx` 区分这条请求的不同分片。等到 P 给 D 传上下文时，再用 `bootstrap_room` 核对这次交接。看日志时，不能用其中一种编号替代另外两种。

接收端把子请求名中的[原始编号还原为 `r7`](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L819-L854)，这样两份结果能找到同一条请求。再看它把特征写到哪里。

[SGLang · receiver.py 第 740–749 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L740-L749)

![receiver.py 红框标出第 742 至 747 行，按分片编号保存特征和网格](plates/code-15-receiver-740.png)

<details>
<summary>展开源码 · 按分片编号保存特征和网格</summary>

```python
def add(self, embedding_data: EmbeddingData):
    _validate_embedding_part(embedding_data, current=self)
    pid = embedding_data.part_idx
    self.ready_list[pid] = True
    self.modality_list[pid] = embedding_data.modality
    self.embedding_list[pid] = embedding_data.get_embedding()
    self.embedding_shape_list[pid] = embedding_data.shape
    self._set_part_grid(pid, embedding_data.modality, embedding_data.get_grid())
    if embedding_data.modality == Modality.VIDEO:
        self._set_video_meta_for_part(pid, embedding_data)
```

</details>

第 742 行取出 `part_idx`，记为 `pid`。下面几行都用同一个下标写入就绪标记、媒体类型、特征、形状和网格。B 先到，写入下标 1，下标 0 仍然空着。A 到了再补 0。CPU 实验中的两行输出正好能看到这个过程。

```text
part 1 ready False slots [False, True]
part 0 ready True slots [True, True]
```

[SGLang · receiver.py 第 701–713 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L701-L713)

![receiver.py 红框标出第 704 至 707 行，按编号读出同类特征并沿行拼接](plates/code-15-receiver-701.png)

<details>
<summary>展开源码 · 按编号读出同类特征并沿行拼接</summary>

```python
def get_embedding(self, is_concat=False):
    if is_concat:
        groups = defaultdict(list)
        for i, e in enumerate(self.embedding_list):
            if e is not None:
                groups[self.modality_list[i]].append(e)
        return {mod: torch.cat(tensors, dim=0) for mod, tensors in groups.items()}
    return self.embedding_list

@property
def ready(self):
    return sum(self.ready_list) == self.num_parts
```

</details>

第 712 行判断收到的份数是否够了。上面的循环按列表从前往后读，同一类媒体用 `dim=0` 沿行拼到一起。于是第 0 到 255 行属于 A，第 256 到 511 行属于 B。这里和前一节正好能对照着看，拼不同层的特征增加列，拼不同图片增加行。

`ready=True` 只说明视觉结果齐了。调度器仍要准备模型输入，等待能容纳这条请求的批次。测量 E 的速度时，把后面的等待全算进去会高估视觉耗时。

### 从视觉矩阵的下标 256 到提示词的下标 266

实验构造了一段很短的输入，先放 4 个文字 token，两图中间放 3 个，末尾放 21 个。每张图各有一个开始标记、一个占位符和一个结束标记。展开前总共 34 个位置。

[SGLang · base_processor.py 第 671–682 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/base_processor.py#L671-L682)

![base_processor.py 红框标出第 675 至 678 行，按网格和合并面积计算图片占用的位置数](plates/code-15-base_processor-671.png)

<details>
<summary>展开源码 · 按网格和合并面积计算图片占用的位置数</summary>

```python
img_idx = 0
video_idx = 0
audio_idx = 0
for mm_start_idx, modality in vision_start_indices:
    if modality == Modality.IMAGE:
        mm_token_num = img_grid_thw[img_idx].prod() // (spatial_merge_size**2)
        mm_token_id = img_token_id
        img_idx += 1
    elif modality == Modality.VIDEO:
        mm_token_num = video_grid_thw[video_idx].prod() // (
            spatial_merge_size**2
        )
```

</details>

红框取网格三个维度的乘积，再除以合并面积 4。[接下来的几行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/base_processor.py#L692-L703)保留开始标记，将原来的一个占位符展开成 256 个位置，记下首尾下标，随后保留结束标记。两张图都展开后，长度为 `34 − 2 + 256 + 256 = 544`。

![两张图在特征矩阵和图文序列中的下标对照，灰色表示文字和边界标记](plates/epd-offset.png)

图中下标从 0 开始，两端都计入。沿下排从左往右数一遍。

- A 前面有 4 个文字位置和 1 个开始标记。A 从 5 开始，到 `5 + 256 − 1 = 260` 结束。
- 接下来是 A 的结束标记、3 个文字位置、B 的开始标记，共 5 个位置。B 从 266 开始，到 521 结束。
- 最后还有 B 的结束标记和 21 个文字位置，整段最后一个下标是 543。

[SGLang · qwen_vl.py 第 701–721 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/qwen_vl.py#L701-L721)

![qwen_vl.py 红框标出第 702 至 707 行，用图片特征已消耗的行数作为切片起点](plates/code-15-qwen_vl-701.png)

<details>
<summary>展开源码 · 用图片特征已消耗的行数作为切片起点</summary>

```python
for modality, offset in zip(modality_list, offsets):
    num_tokens = offset[1] - offset[0] + 1
    embedding_start = consumed_per_modality.get(modality, 0)
    embedding_slice = embeddings[modality][
        embedding_start : embedding_start + num_tokens
    ]
    consumed_per_modality[modality] = embedding_start + num_tokens
    model_specific_data = {}
    if modality == Modality.IMAGE:
        # equal embedding rows can use different M-RoPE grids
        model_specific_data["image_grid_thw"] = img_grid_thw[
            image_index : image_index + 1
        ]
        image_index += 1
    mm_items.append(
        MultimodalDataItem(
            modality=modality,
            offsets=[offset],
            precomputed_embeddings=embedding_slice,
            model_specific_data=model_specific_data,
        )
```

</details>

红框里的两个变量分别对应图中的上下两排。`offset` 指向下排的提示词，`embedding_start` 指向上排的特征矩阵。

轮到 B 时，`offset` 给出 `(266, 521)`，所以要取 `521 − 266 + 1 = 256` 行。前面已经用掉 A 的 256 行，`embedding_start` 就是 256。Python 切片右端不含在内，实际取 `[256:512]`。如果拿提示词的起点 266 去切，就会跳过 B 的前 10 行。

第 710 行还有个细节。即使两张图的特征行数一样，每张图仍然要取自己的 `image_grid_thw`。A 和 B 的第 17 个位置就在不同的行上。

到这里，P 才能把照片的特征和提问放在各自的位置上。接下来的语言模型会一起处理它们。比如末尾的“按顺序读数”可以关注两张图，后面生成的内容还可以继续关注整个问题。

本例的下标从 0 数到 543，下一步就要写下标 544。模型做位置编码时用到的坐标却是 80。两者的换算见[图文位置编码的双图复算](https://github.com/AkiYangDev/sglang/issues/69)。

## 4. P 把上下文和首个输出交给 D

语言模型在 P 上逐层读完这 544 个位置。每层会为这些位置算出 Key 和 Value。以后每写一个新 token，注意力都要查找前面的信息。有了保留下来的 KV，D 可以用新位置产生的查询向量（Query）和过去的 Key 计算相关性，再按相关性汇集 Value，省去从第一张照片开始重算的开销。

如果只交接两张图片的特征，D 仍要把图和问题送进语言模型，从头完成一次预填充。这正是第二次交接传 KV 的缘由。

### D 先告知可写入的页

KV 很大，服务通常把存储空间分成固定大小的页。一条请求用的几页在设备内存中可以互不相邻。P 上存放这条请求的页号和 D 上接收它的页号也可以完全不同。

[SGLang · decode.py 第 2251–2261 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/decode.py#L2251-L2261)

![decode.py 红框标出第 2256 至 2260 行，D 把接收页和元数据位置发给 P](plates/code-15-decode-2251.png)

<details>
<summary>展开源码 · D 把接收页和元数据位置发给 P</summary>

```python
    # Register before send_metadata, which triggers the STAGING_REQ
    # prefetch (dropped for an unregistered room); tiny race, correct order.
    self.transfer_queue.staging_handler.register_decode_req(
        decode_req.req.bootstrap_room, decode_req
    )
args = (page_indices, decode_req.metadata_buffer_index, state_indices)
if ready is not None:
    decode_req.pending_metadata = (ready, args, metadata_kwargs)
else:
    decode_req.kv_receiver.send_metadata(*args, **metadata_kwargs)
if (
```

</details>

第 2256 行把 `page_indices` 和 `metadata_buffer_index` 放在一起。前者给 KV 指路，后者指定首个输出编号等小量信息放在哪里。有的准备工作还没完成时，先把这次发送记在 `pending_metadata` 里，条件满足后再发。看日志时要区分 **D 发接收信息**和 **P 发实际数据**。

<details>
<summary>分块预填充源码 · 计算到第 300 个位置，先发前 256 个的例子</summary>

[SGLang · prefill.py 第 2633–2643 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/prefill.py#L2633-L2643)

![prefill.py 红框标出第 2638 至 2641 行，非末块的发送边界退到上一整页](plates/code-15-prefill-2633.png)

<details>
<summary>展开源码 · 非末块的发送边界退到上一整页</summary>

```python
page_size = self.token_to_kv_pool_allocator.page_size
start_idx = req.start_send_idx
transfer_input_len = len(req.origin_input_ids)
last = end_idx == transfer_input_len

if not last:
    end_idx = clamp_kv_send_end(req, self.tree_cache, end_idx=end_idx)
    # if not the last send and the last page is partial, delay the last partial page to the next send
    end_idx = end_idx - end_idx % page_size
    if self.enable_staging:
        # Staging identifies chunks positionally against a uniform
```

</details>

假设每页放 128 个位置，当前从 0 开始发送，还没到最后一块，其他限制也没有把 `end_idx` 压低。P 已算出 300 个位置，红框让本次发送的结束边界变成 `300 − 300 % 128 = 256`。两整页可以先发，余下 44 个位置留到下一次。最后一块不走这个向下取整分支。

因此，看到 P 尚未处理完整个输入、D 已经在接收一部分 KV，可以先核对分块大小和发送边界。D 仍要等这次生成需要的数据齐备。

</details>

### P 交付首个 token，D 从它继续

假设输入记作 `X`，第一个输出的编号记作 `y₁`。普通生成、不启用投机解码时，可以把两次前向计算写成两行。

```text
P 读 X             → 留下 KV(X)，选出 y₁
D 读 y₁，查 KV(X)  → 追加 y₁ 的 KV，选出 y₂
```

第一次计算已经选出了 `y₁`，但还没有把 `y₁` 当输入读过。因此第一次交接的输入 KV 只算 544 个位置。D 还需要拿到 `y₁` 的编号。

[SGLang · utils.py 第 1109–1118 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/utils.py#L1109-L1118)

![utils.py 红框标出第 1113 至 1115 行，把首个输出编号写入元数据](plates/code-15-utils-1109.png)

<details>
<summary>展开源码 · 把首个输出编号写入元数据</summary>

```python
def set_buf(self, req: Req, first_output_id: Optional[int] = None):
    # first_output_id: the sampled first token, for a send made before the
    # request's result appends it to output_ids.
    self._set_customized_info(req)
    self.output_ids[req.metadata_buffer_index][0] = (
        req.output_ids[0] if first_output_id is None else first_output_id
    )
    # The cached_tokens buffer is (size, 16); slots 0-3 hold cached token
    # counts and slots 4-6 are reused for multimodal prompt token counts
    # (slots 7-15 remain spare). This avoids adding new RDMA buffers.
```

</details>

红框的两个来源对应同一个 token。通常从 `req.output_ids[0]` 取。如果发送时结果还没追加到输出列表，调用方可以把已经选好的 `first_output_id` 直接传进来。两种写法都只写元数据缓冲区的第一个位置。

<details>
<summary>D 侧源码 · 核对本次交接，再把编号记入输出</summary>

[SGLang · decode.py 第 2629–2638 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/decode.py#L2629-L2638)

![decode.py 红框标出第 2630 至 2635 行，核对收到的交接编号](plates/code-15-decode-2629.png)

<details>
<summary>展开源码 · 核对收到的交接编号</summary>

```python
# Validate bootstrap_room to detect context corruption
actual_room = output_bootstrap_room[0].item()
expected_room = (
    decode_req.req.bootstrap_room
    if decode_req.req.bootstrap_room is not None
    else 0
)

if _is_fake_transfer(decode_req.req):
    pass
```

</details>

`bootstrap_room` 是这一次 P 和 D 对接用的编号。前面的 `part_idx` 用来区分同一请求里的图片分片。这里的编号用于核对读回的元数据属于哪一次交接。走真实传输且[两边编号不符](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/decode.py#L2657-L2675)时，请求会被终止。这个检查管不到照片内部有没有放反。

[SGLang · decode.py 第 2682–2695 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/decode.py#L2682-L2695)

![decode.py 红框标出第 2690 至 2692 行，从实际传输结果取出首个输出](plates/code-15-decode-2682.png)

<details>
<summary>展开源码 · 从实际传输结果取出首个输出</summary>

```python
resumes_output = decode_req.is_rebootstrap
if resumes_output:
    assert len(decode_req.req.output_ids) > 0, decode_req.req.rid
else:
    if _is_fake_transfer(decode_req.req):
        committed_output_id = _generate_fake_prefill_handoff_output_id(
            decode_req.req
        )
    else:
        committed_output_id = output_id[0].item()
        customized_info = self.metadata_buffers.get_customized_info(idx)
        if customized_info is not None:
            if decode_req.req.customized_info is None:
                decode_req.req.customized_info = {}
```

</details>

初次交接、实际传输时读第 2691 行。D 从 `output_id[0]` 取出首个输出。上面的恢复分支处理已有输出的请求，测试用的模拟传输另有分支。

[SGLang · batch_result_processor.py 第 1984–1995 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L1984-L1995)

![batch_result_processor.py 红框标出第 1987 至 1989 行，把 P 选好的 token 记到 D 的输出里](plates/code-15-batch_result_processor-1984.png)

<details>
<summary>展开源码 · 把 P 选好的 token 记到 D 的输出里</summary>

```python
    sampling_mask_idx: Optional[np.ndarray] = None,
    sampling_mask_logprobs: Optional[np.ndarray] = None,
) -> None:
    """Commit the PD prefill worker's sampled token to a decode request."""
    req.output_ids.append(token_id)
    self._maybe_update_reasoning_tokens(req, token_id)
    # PREBUILT can replay this handoff after retraction without sampling again.
    if req.grammar is not None:
        try:
            req.grammar.accept_token(token_id)
        except ValueError as e:
            # The PREBUILT result handles completion and KV release together.
```

</details>

第 1988 行把接到的编号追加到 D 的输出列表。假如要求模型按规定格式回答，例如只允许返回一个 JSON 对象，后面的语法检查也要知道已经输出了哪个 token。

</details>

[SGLang · decode_schedule_batch_mixin.py 第 119–129 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py#L119-L129)

![decode_schedule_batch_mixin.py 红框标出第 123 至 128 行，收集每条请求最后确认的 token](plates/code-15-decode_schedule_batch_mixin-119.png)

<details>
<summary>展开源码 · 收集每条请求最后确认的 token</summary>

```python
def process_prebuilt(
    self: ScheduleBatch,
    future_map: FutureMap,
):
    """Relay the last committed token, including on repeated admission."""
    last_tokens: List[int] = []
    for req in self.reqs:
        last_tokens.append(req.output_ids[-1])
        checkpoint_prebuilt_kv_cache(req, self.tree_cache)
    last_tokens_tensor = direct_load_back_ints_to_device(last_tokens, self.device)
```

</details>

现在 D 要组织下一次模型计算了。红框逐条取 `req.output_ids[-1]`，也就是已经确认的最后一个 token。新接手的请求只确认了一个，这里取出的正是 P 给的 `y₁`。[第 137–143 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py#L137-L143)把它暂存起来，供 D 的第一次正式计算取用，推算 `y₂`。恢复执行的请求可能已经输出很多个，因此这里取末尾。

这也解释了一个测量上的例外。[这个版本允许只请求一个 token 时直接由 P 作答](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/docs/docs/advanced_features/pd_disaggregation.mdx#L97-L99)。请求直发 P、没有 `bootstrap_host` 且最多生成一个 token 时，能省掉 KV 传输。通过路由器也有对应的可选开关。用这种配置测到的首 token 时间，不能替代走过 D 的多 token 生成测试。

## 5. 双图请求的视觉特征与 KV 传输量

先按最简单的情况算。两张图都要重新编码，提示词没有命中前缀缓存，特征和 KV 都用 BF16，每个数占 2 字节。按完整模型算一份有效数据，不计多卡复制、内存页对齐、协议头和原始请求体。1 MiB 等于 1,048,576 字节。

![双图示例的有效数据量，视觉特征为 16 MiB，完整输入 KV 为 76.5 MiB](plates/epd-bytes.png)

**E 到 P** 有 512 行视觉特征。每行包含主特征和三组中间特征。

```text
512 行 × 16,384 列 × 2 字节 = 16 MiB
```

**P 到 D** 要算全部 544 个位置。打开[模型配置的 text_config](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json)，语言模型有 36 层。每层有 32 个查询头，共享 8 个 KV 头，每个头宽 128。传输的是 K 和 V，公式里要填 8。误用查询头数会把结果放大四倍。

```text
每个位置  36 层 × 2 份（K 和 V）× 8 个头 × 128 个数 × 2 字节
        = 147,456 字节 = 144 KiB

两张图    512 × 144 KiB = 72 MiB
文字和标记  32 × 144 KiB = 4.5 MiB
合计      544 × 144 KiB = 76.5 MiB
```

现在把用户的问题加长 1,024 个文字 token，照片保持原样。第一笔仍是 16 MiB，第二笔多出 `1,024 × 144 KiB = 144 MiB`。这也是排查时很有用的一组对照。同样两张图，换成长报告后首字变慢，除了查 P 多算了多久，还要看 D 等了多久才有足够的页。

假设两段传输各自能持续达到 10 GiB/s，单看搬运这些字节，分别约需 1.56 ms 和 7.47 ms。这里只做除法，实际带宽要测。D 已有可复用的前缀、KV 使用其他精度、多卡之间有分片或复制，都会改变每条链路上的流量。换成使用其他注意力结构的模型，例如 DeepSeek 的 MLA，也得重新看实际缓存布局。

## 6. 客户端首段延迟与服务端的重叠计时

假设 P 的日志显示只算了 20 ms，D 却报了 28 ms 的 `transfer_duration`。直接相加会得到 48 ms。先看一份假设的时间记录，所有时刻都已经对齐到同一个时钟。

![示例时间线，D 在第 8 至 36 毫秒等待，期间 P 用了 20 毫秒计算](plates/epd-overlap.png)

| 时刻 | 发生的事 |
| --- | --- |
| 0 ms | 客户端发请求 |
| 8 ms | D 已进入传输队列，等数据 |
| 12 ms | 两张图都已到 P，P 开始预填充 |
| 32 ms | P 完成预填充 |
| 36 ms | D 离开传输队列，进入等待调度的队列 |
| 40 ms | 客户端收到第一段非空正文 |

[D 侧的计时定义](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/observability/req_time_stats.py#L1253-L1261)给出的确实是 `36 − 8 = 28 ms`。但这段时间包含了等图片的最后 4 ms，也包含了 P 计算的 20 ms。P 算完到 D 进等待队列只隔了 4 ms。传输可能更早就开始了，最后这 4 ms 里也可能有检查和调度开销。只看这组时间戳，推不出网卡忙了多久。

在真实服务中，先按请求编号关联两端记录，跨机器还要确认时钟同步。没有共同时间基准时，先在各进程内部计算时长，再配合发送、接收事件核对先后。直接拿两台机器的 `perf_counter()` 相减会引入时钟偏差。

### 等图片、等接收空间和等正文返回

**E 已算完一张，P 迟迟没有开算。** 按原请求编号列出每个 `part_idx` 的派发、编码完成和接收时间。假设 A 在 12 ms 才到，B 从 8 ms 提前到 3 ms，两份齐备的时刻仍是 12 ms。若两份都已收到，转查 P 的等待队列和批次容量。

**P 很快，D 很晚才开始接收。** 先看 [D 侧握手和分配时间](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/observability/req_time_stats.py#L1279-L1296)。有细分记录时，`bootstrap_duration` 是建立本次交接所用的时间，`alloc_wait_duration` 记录握手完成到进入传输队列之间的等待。再对照 [P 记录的发送量和速度](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/observability/req_time_stats.py#L1245-L1252)。只有需要判断实际复制跟计算重叠了多少时，才进一步对齐设备时间线和通信记录。

**D 已经拿到首个编号，客户端仍未见字。** 核对 D 的首次调度、输出处理、路由器转发和客户端读流。流式接口可能先返回角色、空内容或推理字段。统计首段正文时，要把这些事件和第一段非空正文区分开。一个流式消息也可能带多个 token。

### D 预留接收空间的时机

在长输入多、生成中的请求又占了大量 KV 页时，过早预留会挤压 D 能同时服务的请求数。SGLang 的 [`--disaggregation-decode-allocation-policy`](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/docs/docs/advanced_features/pd_disaggregation.mdx#L24-L61) 控制的是**单条请求何时开始申请接收空间**。整块 KV 池仍然在那里，所以切换策略后设备总显存读数可能没变化。

| 策略 | D 何时开始为这条请求准备空间 |
| --- | --- |
| `early`，默认 | 可以提前准备。P 排队很久时，已经分到的页也可能长时间闲置 |
| `prefill_start` | P 首次把请求排进计算批次后通知 D，有机会边算后面的块边传前面的块 |
| `prefill_complete` | P 接受最后一块结果后通知 D。D 晚占页，P 要留着 KV 等 D 接收 |

后两项需要 P 和 D 配置一致，并有传输后端、注册服务和并行方式限制。例如这个版本要求使用 Mooncake 或 NIXL，具体条件见上面的版本链接。若瓶颈恰好在 P 的可用页数，延迟到最后才申请可能让 P 更早耗尽空间。

## 7. 按负载选择拆分方式

三个阶段可以在同一服务里执行，也可以各自独立扩容。部署时要先看哪两类工作互相影响。三种角色和三台物理机器没有一一对应的要求。

| 观察到的现象 | 值得先试的部署 |
| --- | --- |
| 请求稀疏，图片小，排队很短 | E、P、D 放一起，保留作基线 |
| 大批新图进来时，正在输出的短问答也会停顿 | E 单独部署，P 和 D 留在一起，观察视觉排队和输出间隔 |
| 长提示词预填充时，多个会话的逐字输出一起变慢 | E 和 P 放一起，D 独立，观察传 KV 的代价 |
| 图片数量和回答长度分别在不同时段升高 | E、P、D 分开，分别看 E 的排队时间、P 等批次和 D 等页的时间 |

例如白天集中识别票据，晚上主要围绕已上传的材料做长问答。白天的新图多，每条回答可能只有一行金额。晚上即使照片少，D 也要维护许多正在生成的长序列。拆分的价值在于可以分别调整资源。代价是增加了通信、排队点和独立服务的资源开销。把原来的设备分成三个小组，还可能让每组更难凑出高效的批次。

做对照时，先固定设备总数、型号、模型、精度和网络拓扑。用同一份到达记录回放相同图片和提示词，固定输出长度策略、并发上限和速率，冷缓存和热缓存分开测。每次只多拆一处。按纯文本、单图、多图分别报请求数、失败数、首段正文延迟、后续输出间隔和总耗时的 P50、P99，再看同一统计窗口内每秒完成多少请求。这里 P50 是中位数，P99 用来看最慢的约 1% 请求从多长时间开始。额外加卡的结果单列。

如果要保护正在打字的会话，可以在包含多张大图的请求到来之前就启动一批长回答，看看它们在图片到来前后的输出间隔。只测新来的图片请求，会漏掉这部分用户的体验。

## 8. CPU 实验记录

最后回到两张照片的顺序。实验用全 1 的矩阵代表 A，全 2 的矩阵代表 B。两块矩阵形状完全一样，数值不同，便于在接收和拼接后检查身份。

用进程内的 ZMQ 通道先发 B、再发 A。脚本从固定版本的源码包中载入元数据编解码、分片聚合、占位符展开、行数检查等函数。另用一份模拟请求，单独调用 P 写交接元数据的函数。下面是本次 CPU 运行的原始输出。

```text
rejected: Embedding size does not match metadata
part 1 ready False slots [False, True]
part 0 ready True slots [True, True]
rejected: duplicate embedding part 0
features [512, 16384] widths 4096 12288
grids [[1, 32, 32], [1, 16, 64]] first values [1.0, 2.0]
prompt 544 image spans (inclusive) [(5, 260), (266, 521)]
rejected: Precomputed multimodal embedding length mismatch for image: expected 256 rows from prompt offsets, got 255
swapped images: row check passed, marker check failed as expected
BF16 MiB: features 16.0 dense KV estimate 76.5
metadata: room 731 token 42 image positions 512
early metadata: token 43
```

实验故意制造了四个错误。前三个在不同地方被发现，最后一个要看内容。

| 操作 | 检查结果 |
| --- | --- |
| 截掉一个 BF16 数 | 少 2 字节，接收端拒绝这帧数据 |
| 重复提交分片 0 | 该位置已收到，拒绝重复写入 |
| A 只给 255 行 | 提示词给 A 留了 256 个位置，行数对不上 |
| 交换 A、B 两份等长特征 | 行数校验通过。A 开头读到了 2，内容检查发现错位 |

<details>
<summary>分片校验源码 · 收到两次 A 不能代替收到 A 和 B</summary>

[SGLang · receiver.py 第 779–789 行](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/disaggregation/encoder/receiver.py#L779-L789)

![receiver.py 红框标出第 784 至 789 行，检查总份数和重复分片](plates/code-15-receiver-779.png)

<details>
<summary>展开源码 · 检查总份数和重复分片</summary>

```python
if current.req_id != embedding_data.req_id:
    raise ValueError(
        f"embedding req_id mismatch: expected {current.req_id}, "
        f"got {embedding_data.req_id}"
    )
if current.num_parts != embedding_data.num_parts:
    raise ValueError(
        f"num_parts changed from {current.num_parts} to {embedding_data.num_parts}"
    )
if current.ready_list[embedding_data.part_idx]:
    raise ValueError(f"duplicate embedding part {embedding_data.part_idx}")
```

</details>

第 784 行要求同一请求中途不能改变总份数。第 788 行检查这一份是否已经收到。和前面 `ready_list` 的计数放在一起看，A 重复到达不会把 B 的空位补上。

最后一个错误是在**正常聚合之后手动交换**两份特征，再调用[预计算特征的布局校验](https://github.com/sgl-project/sglang/blob/f85f18620aab35c025dd3e30c3b9e7d1cbef50c6/python/sglang/srt/multimodal/processors/base_processor.py#L761-L806)。这验证了行数检查的能力边界。前面故意让 B 先到的正常路径，实际还原出的标记是 `[1.0, 2.0]`，顺序正确。

</details>

日志末尾的 731 是人为指定的交接编号。42 和 43 分别来自两次独立调用。第一次从已有输出取 42，第二次把列表清空，直接传入 43。它们都由脚本指定，不能读成模型连续生成了两个 token。

### 复现方法

把 [probe.py](epd/probe.py) 和 [sglang-source.zip](epd/sglang-source.zip) 放在同一空目录。源码包由上面固定的 SGLang 提交导出，保留了许可证。脚本会先校验文件摘要，源码包原样放着即可。

以下为 Linux、Python 3.12 的环境准备命令。实际记录来自 Windows、Python 3.12.14、PyTorch 2.5.1+cpu，无需下载权重。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.4 msgspec==0.22.0 pyzmq==27.3.0
python probe.py
```

看到 `ready` 从 `False` 变为 `True`、两段下标为 `(5, 260)` 和 `(266, 521)`，最后打印 `early metadata: token 43` 并正常退出，说明这些检查都已执行。脚本只运行选定的源码函数，没有启动路由器或模型服务，也没有跨机传输 KV。

换成真实照片做回归时，可以先各自单独编码一次，保留每张图的网格和对应特征。再把相同图片成对送入分离服务，刻意让第二张先回。固定预处理与精度，按图对照合并后的对应切片，允许相同计算路径下已验证的数值误差。最后交换上传顺序再跑一次。这样即使模型偶尔读错仪表，也能先判断送到语言模型的图片顺序是否正确。

---

相关记录可接着看[一条图文请求的完整生命周期](https://github.com/AkiYangDev/sglang/issues/57)、[调度与首 token 延迟](https://github.com/AkiYangDev/sglang/issues/59)、[显存与容量规划](https://github.com/AkiYangDev/sglang/issues/65)和[混合请求的长尾延迟](https://github.com/AkiYangDev/sglang/issues/66)。
