# 多模态与投机解码的协同设计

给模型一张猫的照片，请它描述画面。回答的第一个字“这”已经确定。草稿模型往后猜了四个字。

```text
已经确定    这
草稿续写      只  狗  在  睡
主模型核对    只  猫  在  睡
```

表面看，四个字里对了三个。实际这一轮只接收了草稿里的“只”，再由主模型补上“猫”。读者看到的回答变成了“这只猫”。**“在”和“睡”虽然也对上了，仍要放弃。**

主模型核对“在”时，读到的前文是“这只狗”。一旦改成“这只猫”，它接下来会选哪个字，需要根据新的前文重新算。图片一直是同一张，文字上下文已经变了。

这种让草稿模型先试写一小段、再由主模型一次核对多个位置的做法，叫投机解码（speculative decoding）。连续猜对几个位置时，主模型一次验证就能向前推进多个位置。用在看图回答上，草稿模型还需要得到主模型读图后的信息。主模型纠正一个字之后，两边的缓存也得跟着改。

第 1 至 3 节用 SGLang 的 DSpark 实现走完这一轮。第 4 节单独对照另一种实现，检查图像向量和文字编号的对齐。第 5、6 节讲性能指标和验证方法。**猫图和汉字是按贪心解码手算的例子**，每个字临时当作一个 token（模型处理的一个编号）。真实分词可能把几个字合在一起。源码固定在 [SGLang 主线 9a3e407](https://github.com/sgl-project/sglang/tree/9a3e407e2148804e11591bd18730619b3adb434b)，文末提供可以在 CPU 上复算的代码。这篇讲源码和验证方法，尚未做带图投机解码的整模测速。

**Ascend 部署范围**　这个版本的 DeepSeek V4.1 在 Ascend DSV4 注意力后端启用投机时，只接受 DSpark，验证模式可选 `static` 或 `compact`。第 4 节对照的 MTP（多 token 预测）配置会被这个后端的启动检查拦下。只跟踪 DSpark 时，读完第 3 节可以跳到第 5 节。

<details>
<summary>Ascend 源码　算法与验证模式的两次检查</summary>

[ascend_dsv4_backend.py 第 3570–3587 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3570-L3587)

![ascend_dsv4_backend.py 红框标出第 3576 至 3582 行，检查 DSpark 和两种可用的验证模式](plates/code-9-ascend_dsv4_backend-3570.png)

<details>
<summary>查看红框内代码（第 3576 至 3582 行）</summary>

```python
if not spec_algorithm.is_dspark():
    raise ValueError(
        "DeepSeek-V4.1 on NPU supports only DSpark speculative "
        f"decoding (static mode), got {spec_algorithm!r}."
    )
ragged_mode = read_ragged_verify_mode()
if ragged_mode not in (RaggedVerifyMode.STATIC, RaggedVerifyMode.COMPACT):
```

</details>

[通用模型配置](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L238-L248)允许 EAGLE 和 DSPARK，后端初始化时还有[单独的检查](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3376-L3383)。第 3570 至 3573 行先排除未开启投机和其他模型的情形。第 3576 行检查算法，非 DSpark 会被拒绝。第 3579 行的提示只写了 static，但模式由第 3582 行判断，实际允许 STATIC 和 COMPACT 两项。通过这项检查只说明算法和模式符合后端要求。

</details>

## 1　主模型读图，草稿模型接收上下文

[普通图文请求](https://github.com/AkiYangDev/sglang/issues/57)读完提示后，主模型就能选出第一个字“这”。接下来，普通解码会读入“这”，再预测下一个字。DSpark 则先给出几个候选，让主模型把“这”和这些候选一起读进去。两种做法都要知道模型刚才从图片和问题里读到了什么。

### 图片占位编号、输入向量和隐藏状态

打开调试器看一条图文请求，会看到一串整数、两张很大的数字表。它们都与图片有关，用途各不相同。

| 数据 | 拿一张猫图举例 | 用在什么地方 |
| --- | --- | --- |
| 调度器的 `input_ids` | 图片占据一段位置，其中可以放由图片身份生成的特殊编号 | 区分图片、安排输入位置、匹配缓存 |
| 输入向量 `mm_input_embeds` | 文本位置放词向量，图片位置放视觉编码器处理过的向量 | 让语言模型读到完整的图文输入 |
| 隐藏状态 `hidden_states` | 模型读过某个位置后算出的中间结果，已受前文影响 | 继续计算下一个 token，也能提供给草稿模型 |

把提问从“描述这只动物”改成“只说它的颜色”，图片文件可以完全不变。视觉编码器算出的图像向量仍有复用的机会。到了问题末尾，主模型已经读过不同的文字，最后一个位置的隐藏状态也可能不同。给草稿模型传递这部分信息，它才有机会沿着这次提问继续写。

这里还有个容易踩到的细节。调度器给图片用的[特殊编号](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/req_types.py#L95-L104)可以大于等于 1,000,000。它可以标识“这个位置属于哪张图”，却不能拿来当词表的行号。即使把所有图片位置都换成合法的同一个图像标记，光靠这个标记也区分不了猫和狗。图片的内容要由视觉向量带进模型。

### 第一次读入图文与后续验证

模型第一次读入整段提示的阶段叫 **Prefill（预填充）**。它把图文信息写进各层注意力的键和值缓存，简称 KV 缓存。读完最后一段提示后，主模型可以选出第一个回答 token。例子里就是“这”。

接下来有两种使用这些上下文的方式。普通 Decode 每次沿着已确定的回答续写。Target Verify 则让主模型一次读入若干候选位置，检查草稿能保留多长。下面是 DeepSeek V4.1 判断本轮是否需要准备图文向量的代码。截图取自文首固定提交的 GitHub 源码页，红框标出这次要看的几行。

[deepseek_v4.py 第 5537–5555 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/models/deepseek_v4.py#L5537-L5555)

![deepseek_v4.py 红框标出第 5539 至 5542 行，图文输入准备跳过解码与验证](plates/code-9-deepseek_v4-5537.png)

<details>
<summary>查看红框内代码（第 5539 至 5542 行）</summary>

```python
and not forward_batch.forward_mode.is_decode()
and not forward_batch.forward_mode.is_target_verify()
and forward_batch.mm_inputs is not None
and any(x is not None for x in forward_batch.mm_inputs)
```

</details>

第 5539 和 5540 行分别排除了普通解码和目标验证。初次读图文时，第 5546 行进入 [`_prepare_mm_embeddings`](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/models/deepseek_v4.py#L5443-L5458)，其中第 5452 行复制了一份编号，保留调度器要用的原始值。第 5457 行把拼好的整段向量挂到当前批次上。

再看截图底部第 5553 至 5555 行。这里把特殊编号换成模型认识的图像标记，供模型内部识别图片位置。**模型能看到猫的细节，靠的是前面已拼入的向量。** 后续验证不必每轮从 JPEG 重新认一次猫。

<details>
<summary>从占位编号追到图像向量</summary>

[`pad_mm_tokens`](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/mm_utils.py#L240-L273)按每张图片的起止位置填入编号。两张尺寸相同的图可以占用同样多的位置，编号仍能区分图片身份。[编号范围检查](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/req_types.py#L44-L65)保证这些特殊值与常规词表分开。

长输入可能分几次读完。当前分块只要其中一部分图像向量时，调度器按[整张图的范围与当前分块的交集](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/mm_schedule.py#L312-L338)取行。整段前缀已经命中缓存时，还要按实际剩下的位置计算。完整的 202 行例子见[多模态缓存第 3 节](https://github.com/AkiYangDev/sglang/issues/58)。

</details>

### DSpark 写入草稿侧的 KV

主模型有自己的 KV 缓存。草稿模型也需要在下一轮找到图片、问题和已经确认的文字。两边的网络结构可以不同，不能凭位置相同就假设缓存里的数值能原样互用。

DSpark 在预填充时先[安排草稿侧的写入位置，再运行主模型](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1101-L1119)。主模型返回后，下面几行把它的隐藏状态交给草稿侧。

[dspark_worker_v2.py 第 1152–1169 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1152-L1169)

![dspark_worker_v2.py 红框标出第 1153 至 1159 行，用主模型隐藏状态写入草稿缓存](plates/code-9-dspark_worker_v2-1152.png)

<details>
<summary>查看红框内代码（第 1153 至 1159 行）</summary>

```python
with self._draft_context():
    self._kv_injector.inject_prefill(
        placement,
        target_hidden=logits_output.hidden_states,
        token_indices=logits_output.hidden_states_token_indices,
        target_hidden_is_projected=target_hidden_is_projected,
    )
```

</details>

第 1154 行的 `placement` 记录写到哪里。第 1156 行的 `hidden_states` 提供要用的内容。若只返回了部分位置的隐藏状态，第 1157 行还会带上相应的行号。[写入函数](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_kv_inject.py#L173-L195)先按这些行号选位置，再把隐藏状态、位置和缓存地址一起传下去。最终由[草稿模型的写入函数](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_kv_inject.py#L301-L313)构造自己的缓存。

同一张截图下面，第 1165 至 1168 行把主模型刚选出的“这”和当前序列长度交给下一轮。两份信息各有用途。**缓存给出“前面读过什么”，新编号给出“接下来从哪个字开始”。**

<details>
<summary>带空间坐标的视觉模型</summary>

有的视觉模型用多组坐标描述图片中的位置，代码里称为 mRoPE。图像行在序列中前后相邻，未必在图片里处于同一行。对声明启用这套坐标的草稿模型，预填充会[读取对应的多维位置](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_kv_inject.py#L103-L117)，后续写入也有[结合多模态输入计算位置的分支](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_kv_inject.py#L212-L229)。这个条件由具体草稿模型决定。本文画的一维位置图用来说明提交顺序。

</details>

## 2　一次验证中的四个候选

### 已经确定的“这”也要占一行

假定每轮试写 4 个 token，代码把这个数量记作 `gamma`。主模型要核对的输入有 5 行。

```text
验证输入      这   只   狗   在   睡
逐行预测      只   猫   在   睡   觉
```

看第一列。模型读到“这”，预测下一个字“只”。拿它和验证输入的**第二列**比较，才是在核对草稿的第一个字。第二列同理，读到“这只”，预测“猫”，与第三列的“狗”分歧。

这五行可以在一次前向计算里完成，因为候选已经给齐。模型仍遵守从左到右的规则，每行只能使用它之前和当前位置的信息。第一行预测“只”时看不到后面写好的“狗”。

![把草稿与主模型的下一字预测对齐。只相同，狗与猫不同，后两项即使相同也被丢弃。](plates/09a.png)

<details>
<summary>源码对照　验证宽度与草稿长度</summary>

[dspark_draft.py 第 713–729 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L713-L729)

![dspark_draft.py 红框标出第 718 至 721 行，第零列放已知的起始编号](plates/code-9-dspark_draft-713.png)

<details>
<summary>查看红框内代码（第 718 至 721 行）</summary>

```python
draft_block_ids = self.draft_block_ids_view(bs=bs, device=prefix_lens.device)
if not anchor_prepared:
    draft_block_ids[:, 0].copy_(draft_input.bonus_tokens.view(-1))
draft_positions = positions_2d[:, :query_token_num].reshape(-1)
```

</details>

第 720 行在起始编号尚未准备好时，把 `bonus_tokens` 放入第 0 列。第一轮这个值来自预填充，后面来自上一轮主模型的决定。代码里常叫它 anchor，本文称为起始 token。

[组装验证输入](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1355-L1367)时，如果草稿执行图尚未给出完整编号表，就取第 0 列与后面的草稿拼起来。[DSpark 的配置换算](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_config.py#L74-L81)和[运行时配置](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_config.py#L154-L158)给出 `verify_num_draft_tokens = gamma + 1`。本文用 4 个候选讲解，所以验证宽度为 5。这个宽度只用于算例。

</details>

### 从第一个分歧处截断草稿

以下只讨论贪心解码，也就是每一步取主模型打分最高的编号。限定为一条固定宽度的候选序列，暂不考虑提前停止、长度裁剪和语法约束。

[dflash.py 第 622–628 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/kernels/ops/speculative/dflash.py#L622-L628)

![dflash.py 红框标出第 625 至 628 行，错位比较、累计乘积和主模型的补充编号](plates/code-9-dflash-622.png)

<details>
<summary>查看红框内代码（第 625 至 628 行）</summary>

```python
matches = candidates[:, 1:] == target_predict[:, :-1]
correct_len = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
bonus = target_predict[torch.arange(bs, device=target_predict.device), correct_len]
return correct_len.to(torch.int32), bonus.to(torch.int64)
```

</details>

第 625 行把 `candidates[:, 1:]` 和 `target_predict[:, :-1]` 比较。前者跳过已知的“这”，后者去掉最后一个预测“觉”。如果四个候选全部通过，“觉”才会成为额外输出。逐项比较和连续接收的区别，在第 626 行。

| 从左往右 | 只 | 狗 | 在 | 睡 |
| --- | ---: | ---: | ---: | ---: |
| 与主模型逐项相同 | 1 | 0 | 1 | 1 |
| 从开头连乘到当前项 | 1 | 0 | 0 | 0 |

`cumprod` 就是累计乘积。走到第二项乘上了 0，后面再乘几个 1，结果仍然是 0。最后一行求和得 `correct_len = 1`。这次只有“只”通过。

第 627 行从主模型那一排预测中取下标 1，也就是“猫”。代码把这个由主模型给出的 token 叫 **bonus**。有分歧时它纠正草稿，全对时它继续往后写一个。即使第一个候选就错了，主模型仍能给出一个确定的 token。

<details>
<summary>源码对照　DSpark 调用的贪心验证函数</summary>

截图来自 `dflash.py`。DSpark 在[全部请求都采用贪心策略时](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L1518-L1526)进入 `AcceptGreedy`。它的 [PyTorch 参考路径](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/kernels/ops/speculative/dspark/dspark_accept.py#L1086-L1111)继续调用 [`accept_greedy`](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/kernels/ops/speculative/dspark/dspark_accept.py#L1132-L1156)，后者复用了这个函数。截图第 625 至 628 行是其中便于在 CPU 上复核的实现。实际设备还可以执行融合实现。

随机采样时，单纯比较两个模型各自排名第一的编号会改变采样行为。SGLang 会根据配置进入[其他接收分支](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L1526-L1594)。下面的手算结果只适用于前述贪心条件。

</details>

## 3　输出“只猫”，缓存保留“这只”

这一轮最容易写错的地方是缓存的最后一行。假设图文提示占 222 个位置，从 0 数到 221。预填充结束时，模型已经选定“这”，但它还没把“这”当作下一轮输入读进去。

把输入和输出放在同一条位置轴上，就能看到它们错开了一格。

![图文提示占位置 0 到 221。验证时读取位置 222 的这和 223 的只，输出位置 223 的只和 224 的猫。猫在下一轮读入。](plates/09b.png)

- 读入位置 222 的“这”，算出它的状态，同时预测位置 223 的“只”。
- 读入位置 223 的“只”，算出它的状态，同时预测位置 224 的“猫”。
- 验证输入的第三行实际读到的是“狗”。那一行即使已经算完，也不能拿来当“猫”的状态。

所以本轮有两份长度相同、内容不同的结果。**向回答末尾追加“只猫”，向有效缓存末尾追加“这只”。** 序列已计算长度从 222 变为 224，覆盖位置 0 到 223。“猫”的编号已经确定，下一轮从位置 224 读入它。把本轮输出直接抄成缓存内容，会把这两步混在一起。

### 输出缓冲区中的有效位置

[dspark_verify_window.py 第 758–771 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py#L758-L771)

![dspark_verify_window.py 红框标出第 765 至 770 行，保留连续通过的候选并写入主模型选择](plates/code-9-dspark_verify_window-758.png)

<details>
<summary>查看红框内代码（第 765 至 770 行）</summary>

```python
correct_len = correct_len.to(torch.int64)
keep = (
    torch.arange(gamma, device=draft_tokens.device)[None, :] < correct_len[:, None]
)
out_tokens[:, :gamma] = torch.where(keep, draft_tokens.to(torch.int64), 0)
out_tokens.scatter_(1, correct_len[:, None], bonus[:, None])
```

</details>

第 765 至 769 行生成一个保留范围。这里 `correct_len = 1`，只有第 0 个候选“只”落在范围内。第 770 行的 `scatter_` 把“猫”写到下标 1。宽度为 5 的输出缓冲区就成了 `[只, 猫, 0, 0, 0]`。后面的 0 是填充值，调用者根据有效长度读前两个位置。不能靠搜索第一个 0 来判断回答结束，0 本身也可能是合法的词表编号。

<details>
<summary>源码对照　提交长度、草稿缓存与下一轮起点</summary>

[dspark_accept.py 第 1253–1265 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/kernels/ops/speculative/dspark/dspark_accept.py#L1253-L1265)

![dspark_accept.py 红框标出第 1259 至 1260 行，有效长度增加正确草稿数加一](plates/code-9-dspark_accept-1253.png)

<details>
<summary>查看红框内代码（第 1259 至 1260 行）</summary>

```python
commit_lens = correct_len.to(torch.int32) + 1
new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
```

</details>

第 1259 行的 `+ 1` 有两种读法。从输出看，接收一个草稿，再加主模型给出的一个 token。从缓存看，读入一个已知起始 token，再加一个有效草稿。第 1260 行把这个长度加到原有前缀上。

[验证结果组装](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L1322-L1341)同时保存了猜对数、输出编号、提交长度和新的序列长度。单独执行缓存写入的路径将[本轮有效长度交给写入逻辑](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1530-L1543)，再按[位置、缓存地址和有效长度写入草稿侧状态](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L582-L591)。这保证后续计算只沿着有效位置继续。被否决位置的临时存储没有必要在这一刻逐字节清零。

进入[下一轮草稿输入](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1571-L1581)的是 `bonus_tokens` 和 `new_seq_lens`，对应“猫”和 224。位置 224 不能再沿用“狗”的结果。

### 下一轮从“猫”开始

假设草稿模型接着“这只猫”猜下一个字是“在”，主模型读完“猫”却选了“正”。图里只画到位置 225，右边的候选省略。

![位置 224 上，首轮的狗被否决，主模型写出猫，下一轮才读入猫。第二轮的在也被否决，输出正。](plates/10-next.png)

沿着蓝色的 224 列从上往下读。第一轮虽然算过“狗”，有效缓存只到 223。“猫”先作为答案返回，下一轮才作为输入读进来。第二轮连第一个候选都没猜中，但主模型已经读过“猫”，有效长度仍从 224 增到 225，回答也从“这只猫”变成“这只猫正”。

这里能检查一个很具体的错误。若第二轮开始时把有效长度填成 225，程序就会以为位置 224 已经算过了。上一轮在这个位置算的是“狗”，沿用那一行就接错了前文。

</details>

### 多模态请求的长度估算

做运行时优化时，有时想在设备结果尚未返回之前，先算一个序列长度上界。图片在请求里可能只写成一个标记，进入模型后却占去数百个位置。直接从外部请求里数标记，可能低估模型要用的缓存长度。

<details>
<summary>源码对照　多模态请求返回空的候选长度上界</summary>

[dspark_verify.py 第 117–131 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L117-L131)

![dspark_verify.py 红框标出第 126 至 129 行，多模态请求不使用候选长度估算](plates/code-9-dspark_verify-117.png)

<details>
<summary>查看红框内代码（第 126 至 129 行）</summary>

```python
    or getattr(req, "input_embeds", None) is not None
    or getattr(req, "multimodal_inputs", None) is not None
):
    return None
```

</details>

第 126 至 129 行遇到外部输入向量或多模态输入，就返回 `None`。普通请求可以继续走第 130 行，用输入编号数和最大生成长度估算。

看[调用处](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L510-L526)，这里设置的是 `candidate_max_seq_len_upper_bound`，只在特定条件下尝试估算。返回 `None` 表示本次不提供这个估算值。下面仍然准备验证批次并调用主模型。仅从这一处返回值，推不出多模态投机解码被关闭。

</details>

## 4　NextN 输入中的图像行对齐

这一节独立看另一条调用链。上文 DSpark 核对的是验证后保留哪些位置。这里要核对的是草稿模型第一次接收图文输入时，每一行隐藏状态旁边配的是哪个输入。两段代码发生在不同阶段，下面的左移操作不属于上一轮 DSpark 验证。

以 MTP 为例，下面跟踪 NextN 配合 EAGLE worker 的实现。启动参数名、负责组织批次的 worker、最终执行的模型类要分开看。[参数解析](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/arg_groups/speculative_hook.py#L151-L160)中，普通 NEXTN 配置会进入 EAGLE，也有专用模型走其他分支。这里的 worker 是负责组织草稿输入和发起模型计算的那段程序。

### 每条请求各自左移一位

假设一个批次里有两条请求。A 发图，B 只发文字。为把下标画清楚，图中把一张图片缩成两行向量，“图 1”和“图 2”属于同一张图。两条提示都在这一轮读完。

![请求 A 的输入为看、图一、图二、答。左移后为图一、图二、答、这。请求 B 单独从请、说变为说、好。主模型隐藏状态保留原行序。](plates/09c.png)

主模型读完“看”的位置，草稿侧把这个位置的隐藏状态和紧跟其后的“图 1”配在一起。读完“图 1”的状态配“图 2”。最后，读完“答”的状态配主模型刚选出的“这”。下面那排 `A[0]`、`A[1]` 表示主模型原来的行号。

如果把两条请求拼起来整体左移，A 的最后一行会拿到 B 开头的“请”。程序仍能得到相同形状的张量，内容却串到了另一条请求。实现必须在每个请求自己的边界上补尾项。

[eagle_worker_v2.py 第 1225–1246 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/eagle_worker_v2.py#L1225-L1246)

![eagle_worker_v2.py 红框标出第 1233 至 1242 行，按每条请求的长度分别移动编号和向量](plates/code-9-eagle_worker_v2-1225.png)

<details>
<summary>查看红框内代码（第 1233 至 1242 行）</summary>

```python
for i, extend_len in enumerate(batch.extend_lens):
    input_ids = batch.input_ids[pt : pt + extend_len]
    new_input_ids[pt : pt + extend_len].copy_(
        torch.cat((input_ids[1:], tail_tokens[i].reshape(1)))
    )
    if mm_input_embeds is not None:
        rotated_mm[pt : pt + extend_len - 1].copy_(
            mm_input_embeds[pt + 1 : pt + extend_len]
        )
    pt += extend_len
```

</details>

这里看常规、未拆分的草稿预填充分支。第 1233 行按每条请求的 `extend_len` 循环。第 1235 至 1237 行去掉本段第一个编号，在末尾补上自己的尾项。第 1239 至 1241 行给输入向量做相同的移动，只复制前 `L − 1` 行。最后一行留给下游补齐。第 1242 行才把起点挪到下一条请求。

主模型隐藏状态[单独放进 `spec_info`](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/eagle_worker_v2.py#L1343-L1352)。左移的是与它配对的编号和向量。若隐藏状态也一起左移，两边又回到了同一位置。

### 一张图片跨过预填充分块边界

提示还没读完时，本段末尾通常应该接原提示的下一个编号。若下一位恰好在图片内部，调度器可能看到的是一个超出词表范围的特殊值。

[schedule_batch.py 第 404–414 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/schedule_batch.py#L404-L414)

![schedule_batch.py 红框标出第 408 至 414 行，只检查分块后紧邻的编号](plates/code-9-schedule_batch-404.png)

<details>
<summary>查看红框内代码（第 408 至 414 行）</summary>

```python
fill_len = chunked_req.extend_end
origin_ids = chunked_req.origin_input_ids
if fill_len >= len(origin_ids):
    return None
if origin_ids[fill_len] < vocab_size:
    return int(origin_ids[fill_len])
return None
```

</details>

第 408 行的 `extend_end` 指向当前分块之后的第一个位置。第 412 行只查这一个位置。若编号小于词表大小，函数返回该编号。若是超出词表的图像占位值，就返回 `None`。它没有继续向后搜索文字。

<details>
<summary>源码对照　尾项的覆盖条件和三组 CPU 输入</summary>

[eagle_utils.py 第 149–162 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/eagle_utils.py#L149-L162)

![eagle_utils.py 红框标出第 152 至 160 行，有合法覆盖值才更改本次分块请求](plates/code-9-eagle_utils-149.png)

<details>
<summary>查看红框内代码（第 152 至 160 行）</summary>

```python
next_prompt_token = batch.chunked_req_next_prompt_token
if next_prompt_token is not None:
    for i, r in enumerate(batch.reqs):
        if r is batch.chunked_req:
            tail_tokens = tail_tokens.clone()
            # Keep the scalar as a kernel argument. Assigning a Python scalar
            # through scalar indexing issues a pageable H2D copy and
            # synchronizes the current CUDA stream before draft extend.
            tail_tokens[i : i + 1].fill_(next_prompt_token)
```

</details>

第 151 行先用 `next_token_ids` 准备默认尾项。第 153 行只有在调度器提供了下一位提示编号时才进入循环。第 155 至 160 行只替换正在分块的那条请求，其他请求保持原值。

下面是文末脚本直接调用[调度器取下一位](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/schedule_batch.py#L400-L414)和[worker 选择尾项](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/eagle_utils.py#L146-L162)的结果。测试词表大小设为 100，两条请求的初值是 `[47, 48]`，只有第一条在分块。

| 当前块后面紧跟的输入 | 调度器给出的覆盖值 | 两条请求的尾项 |
| --- | --- | --- |
| 文本编号 24 | 24 | `[24, 48]` |
| 图像占位值 1,000,001 | `None` | `[47, 48]` |
| 没有下一位 | `None` | `[47, 48]` |

后两行的返回结果相同，含义不同。最后一行已经读完提示。中间一行仍有图片没读完。保留 47 只能说明没有用越界占位值覆盖它，47 也没有因此变成下一行的视觉向量。要判断整体是否正确，还需要看具体草稿模型怎样使用这个位置。

</details>

### DeepSeek V4 NextN 的输入检查

worker 里能看到图像向量随编号左移。继续跟到模型入口，可以看到还有一处需要验证的衔接。

[目标模型结果](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/eagle_worker_v2.py#L2043-L2055)中有隐藏状态、新编号和 `mm_input_embeds` 三项。worker 把移动后的向量[放进 `forward_batch.mm_input_embeds`](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/speculative/eagle_worker_v2.py#L1369-L1372)。模型函数参数里的 `input_embeds` 与这个批次字段是两个不同的入口。

[deepseek_v4_nextn.py 第 309–323 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/models/deepseek_v4_nextn.py#L309-L323)

![deepseek_v4_nextn.py 红框标出第 316 至 316 行，V4 NextN 外层传入的三个参数](plates/code-9-deepseek_v4_nextn-309.png)

<details>
<summary>查看红框内代码（第 316 至 316 行）</summary>

```python
hidden_states, pre_hc_head = self.model(input_ids, positions, forward_batch)
```

</details>

第 316 行只把 `input_ids`、`positions` 和 `forward_batch` 传给内层模型。批次对象里可以带着图像向量，内层仍然得主动取用。

[deepseek_v4_nextn.py 第 148–168 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/models/deepseek_v4_nextn.py#L148-L168)

![deepseek_v4_nextn.py 红框标出第 153 至 156 行，未提供输入向量时按编号查表](plates/code-9-deepseek_v4_nextn-148.png)

<details>
<summary>查看红框内代码（第 153 至 156 行）</summary>

```python
if input_embeds is None:
    hidden_states = self.embed_tokens(input_ids)
else:
    hidden_states = input_embeds
```

</details>

截图第 151 行的 `input_embeds` 默认是 `None`。从上面的调用进来，普通分支会在第 154 行按编号查词表。第 161 至 168 行确实用到了主模型的隐藏状态，并与输入向量各自变换后相加。**主模型的隐藏状态已经传到这里，左移后的图像输入向量却没有在这条调用链上被显式取出。**

如果此时 `input_ids` 里还保留词表之外的图像占位值，就存在错误查表的风险。检查时要记录进入本层的实际编号范围、图像行对应的向量和词嵌入层自己的并行方式。仅凭服务启动时的总卡数不能推断这次查表会怎样执行。

适配时可以在查表之前做一次小范围核对。取上图请求 A 左移后的前两行，和主模型输入里原来的第 1、2 行逐行比较（下标从 0 开始）。如果采用直接复用输入向量的方案，它们应该分别对应同一张图的两行。再单独检查 A 的尾行来自“这”、B 的尾行来自“好”。这组检查能把图片行丢失、位置偏移和误用相邻请求的数据这三类错误分开。

<details>
<summary>对照实现　另一份 NextN 模型显式读取图文向量</summary>

[deepseek_nextn.py 第 159–172 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/models/deepseek_nextn.py#L159-L172)

![deepseek_nextn.py 红框标出第 165 至 169 行，根据请求末行位置补上尾项词向量](plates/code-9-deepseek_nextn-159.png)

<details>
<summary>查看红框内代码（第 165 至 169 行）</summary>

```python
assert input_embeds is not None
last_indices = (
    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
).long()
input_embeds[last_indices] = self.embed_tokens(input_ids[last_indices])
```

</details>

这张截图来自 `deepseek_nextn.py`，上两张来自 `deepseek_v4_nextn.py`。这里第 159 行直接读取批次里准备好的图文向量。在截图所列的多模态预填充条件成立时，第 166 至 169 行根据每条请求的起点和长度找出最后一行，只为各自新增的尾项查词表。它给出了检查数据交接的一个参照。

DeepSeek V4 NextN [构造词嵌入层](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/models/deepseek_v4_nextn.py#L69-L76)时会考虑是否启用 DP Attention。[单分片分支](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/layers/vocab_parallel_embedding.py#L524-L529)直接把编号交给嵌入实现。[多分片的普通分支](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/layers/vocab_parallel_embedding.py#L545-L557)有本地编号映射和掩码，入口还有[越界检查](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/layers/vocab_parallel_embedding.py#L560-L566)。把一个越界编号改成 0 只能换成词表第 0 行，无法还原图片对应的向量。

这部分是对固定版本的源码检查。本文没有在 Ascend 或 CUDA 上复现这个组合的整模故障，也没有测出它对接受率的影响。其他 NextN 实现的处理方式需要结合该模型的训练输入约定、分块边界和向量形状验证后再沿用。

</details>

## 5　接受长度、接受率与实际耗时

### 每轮新增的 token 数与猜中的草稿数

把刚才的例子再补上两种极端情况。下面是三个独立样本，每个样本的起始 token 都已经确定，每次提出 4 个候选，没有提前结束。

| 情况 | 起始 token | 草稿 | 本轮新增输出 | 接收草稿数 |
| --- | --- | --- | --- | ---: |
| 第二个猜错 | 这 | 只狗在睡 | 只猫 | 1 |
| 全部猜对 | 猫 | 正在睡觉 | 正在睡觉。 | 4 |
| 第一个就错 | 这 | 猫在睡觉 | 只 | 0 |

三次验证一共输出 `2 + 5 + 1 = 8` 个 token，其中 5 个来自被接受的草稿，另外 3 个由主模型给出。

- **平均接受长度（AL）**是每条请求每次验证平均推进的长度。这里是 `8 ÷ 3 ≈ 2.67` 个 token。
- **草稿接受率**只算连续通过的草稿。这里是 `5 ÷ 12 ≈ 41.67%`。起始 token 和主模型补出的 token 都不算猜对的草稿。

<details>
<summary>指标源码　批次大小与分母</summary>

[metrics_reporter.py 第 994–1007 行](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/scheduler_components/metrics_reporter.py#L994-L1007)

![metrics_reporter.py 红框标出第 999 至 1007 行，固定宽度的接受率分母](plates/code-9-metrics_reporter-994.png)

<details>
<summary>查看红框内代码（第 999 至 1007 行）</summary>

```python
num_correct_drafts = self.spec_num_correct_drafts
if get_spec().speculative_num_draft_tokens:
    draft_per_round = get_spec().speculative_num_draft_tokens - 1
else:
    draft_per_round = get_spec().speculative_num_steps or 0
total_draft_tokens = self.spec_num_forward_ct * draft_per_round
spec_accept_rate = (
    num_correct_drafts / total_draft_tokens if total_draft_tokens > 0 else 0
)
```

</details>

[统计更新函数](https://github.com/sgl-project/sglang/blob/9a3e407e2148804e11591bd18730619b3adb434b/python/sglang/srt/managers/scheduler_components/metrics_reporter.py#L570-L581)把本批次的请求数 `bs` 加进 `spec_num_forward_ct`。上面三条请求即使在同一次批量前向里完成验证，分母也要加 3。

第 994 至 998 行算平均接受长度。第 999 至 1007 行算接受率。配置了 `speculative_num_draft_tokens` 时，第 1001 行先减去起始位置。验证宽度为 5，草稿有 4 个，刚好对应上表。

在这个固定宽度、每轮补一个 token 的例子里，可以用 `1 + 4 × 5/12 = 2.67` 交叉核对。若实际验证长度可变、候选被裁剪或请求提前结束，要再核对日志使用的配置宽度、实际参与验证的数量和最终返回的长度。不要把固定宽度下的等式直接套到所有部署上。

</details>

### 短答案与长描述

再单独算第 3 节的连续两轮。第一轮接收 1 个草稿，第二轮接收 0 个。假设每轮都给出 4 个候选，草稿接受率就是 `1 ÷ 8 = 12.5%`。回答却增加了“只、猫、正”三个字，平均每轮推进 `3 ÷ 2 = 1.5` 个位置。接受率只统计猜中的草稿。计算每轮推进的长度时，还要计入主模型给出的“猫”和“正”。

AL 为 2.67 的意思是每轮平均推进 2.67 个位置。要换算成耗时，还缺一项数据，即完成这一轮花了多久。草稿生成、主模型验证、结果整理和缓存更新都需要时间，部分工作还可能重叠。

用一组**假设时间**做估算。普通解码每个 token 用 10 ms。若三轮投机合计用 60 ms，得到 8 个 token，平均每个 7.5 ms。若同样三轮花了 90 ms，接受长度完全相同，每个 token 却要 11.25 ms，比普通解码还慢。在这组假设下，普通解码写完 8 个 token 共用 80 ms。投机的三轮总耗时要低于 80 ms，平均每轮低于约 26.67 ms，才会更快。计时从相同的已确认前文开始，直接量经过的时间，避免把重叠的算子重复相加。

输入图片之后只需回答一个词时，模型读图和预填充就可能占掉大部分时间。若首个 token 已满足停止条件，甚至没有后续解码可供加速。换成连续描述图片中的人物、动作和背景，才有更多轮次来摊薄准备草稿的成本。与此同时，大图也可能让每轮注意力要读的上下文更长。

[本系列的首段延迟实验](https://github.com/AkiYangDev/sglang/issues/59)关闭了投机解码。它能解释首段返回和后续停顿的区别，不能用作这两个算法的加速数据。

## 6　复算与整模验证

### 在 CPU 上复算候选接收

下载 [spec_walk.py](spec_walk.py)，在文件所在目录执行。它只用 Python 标准库，把汉字换成小整数，便于逐项检查。

```bash
python3 spec_walk.py
```

第一条样本里，`0、1、2、3、4、5、6` 分别表示“这、只、狗、在、睡、猫、觉”。下面这行输出把第 3 节的两排位置写在了一起。

```text
partial KV inputs (0, 1) new output (1, 5) length 224
```

`KV inputs` 列出用于计算有效状态的输入编号，脚本没有生成真实 KV 张量。`new output` 是本轮新确定的编号。末尾应看到 `PASS 510 match patterns`。数字 510 来自逐一枚举 1 至 8 个候选各自“相同或不同”的所有组合，即 `2¹ + 2² + … + 2⁸`。

再看输出中的 `round 2`。这里沿用第一轮的最后一个输出 `5`（猫）和有效长度 `224`。新编号 `7` 表示“正”。第二轮首个草稿 `3`（在）与预测不符，只有“猫”进入有效缓存，“正”成为下一轮起点。

```text
round 2 KV inputs (5,) new output (7,) length 225
```

脚本另外运行这两轮来检查前后交接，计算上表的指标时仍只用三个独立样本。

<details>
<summary>用固定提交中的 PyTorch 函数交叉验证</summary>

把 [spec_check.py](spec_check.py) 和 `spec_walk.py` 放在同一目录。需要 Git、Python 3.10 或以上、PyTorch 和 msgspec。下面的命令从已有 SGLang 仓库读取本文版本，不会切换工作分支。

```bash
SGLANG_REPO=/path/to/sglang
REV=9a3e407e2148804e11591bd18730619b3adb434b
git -C "$SGLANG_REPO" cat-file -e "$REV^{commit}" || git -C "$SGLANG_REPO" fetch https://github.com/sgl-project/sglang.git "$REV"
python3 spec_check.py "$SGLANG_REPO"
```

脚本通过 `git show` 读取指定源码，按函数名提取本次用到的定义。给定主模型每行已经选好的编号，在 CPU 上运行贪心接收、有效长度更新和输出拼装，再把结果与前一个小程序逐项核对。另测了分块尾项和候选长度上界。

本次运行结果如下。

```text
following 24 override 24 tails [24, 48]
following 1000001 override None tails [47, 48]
following None override None tails [47, 48]
PASS 510 patterns, 3 examples, 3 tails and 2 length bounds
```

这些断言覆盖了给定预测之后的参考计算。没有加载权重、执行图像编码器、运行设备融合内核或验证整模吞吐。

</details>

### 整模对照的输入与检查项

在同一份模型、同一台设备上，先关闭投机，用贪心解码记录每条请求生成的 token ID。再启用该后端支持的草稿模型，保留相同图片字节、提示模板、图片顺序、停止条件和缓存状态。先从单请求开始，再把图文请求与纯文本请求放在同一批。

| 测试输入 | 重点核对 |
| --- | --- |
| 一张猫图，要求只答动物名称 | 首个生成编号、结束位置、是否多输出了尾项 |
| 同一张图，改成长描述 | 第一次分歧前后的候选、主模型输出、下一轮起始编号 |
| 猫狗两图，再交换顺序 | 每张图的区间和向量次序，交换前后分别与各自的关闭投机结果比较 |
| 分块边界落在图前、图内、图后 | 下一个提示编号、草稿尾项、左移后的向量以及下一块的起点 |
| 图文 A 和纯文本 B 混批，两条长度不同 | A 的尾部是否混入 B 的开头，B 单独运行与混批时的输出 |
| 冷缓存与重复前缀 | 实际重算区间、已提交长度和命中后的首个验证位置 |

如果输出不同，先找两边第一个不一致的编号。在相同已确认前文上，比较主模型普通解码与验证时对应那一行的最高分候选和分数差。若主模型选择相同，重点检查接收长度、补出的编号、输出拼装和缓存位置。若主模型选择已不同，再往前查图像向量、位置、注意力可见范围和数值误差。两边都答错同一道题时，仍需单独核对图片输入和答案标注。

性能对照另开一组固定输出长度的请求。区分单图与多图、短答与长答、单请求与常用并发，保持请求数、到达速率、预热和计时窗口一致。记录首段延迟、首段到第二段的停顿、后续每 token 耗时、整段耗时、输出吞吐和失败数，再对照接受长度与接受率。这样能看出时间究竟省在了连续生成阶段，还是花在了草稿准备和验证上。
