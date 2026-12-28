# 一条多模态请求在 SGLang 中的完整生命周期

给模型发一张纯红色的 PNG，再问一句“这张图是什么颜色？只回答 RED 或 BLUE”。屏幕上很快出现了三个字母 `RED`。

这次请求的用量记录里有三个数字。

| 接口返回的字段 | 这次的值 | 含义 |
| --- | ---: | --- |
| `prompt_tokens` | 222 | 接口统计的输入 token 数，包含图像段 |
| `completion_tokens` | 2 | 服务统计的生成 token 数 |
| `total_tokens` | 224 | 输入与输出合计 |

**222 个输入位置里，光这张红图就占了 202 个。** 这个数可以从图片尺寸一步步算出来。输出的 2 个 token 有哪些编号，单看这张用量表还无法确定。

![红图从客户端进入前端，再到调度和推理，生成的编号经反分词变成文字，最后通过原连接返回。](plates/06a.png)

*图 1　从上往下读。箭头标出交接时传递的东西，纵向间距不表示耗时。为便于阅读，图中只画了一轮输出，省略了角色和用量事件。*

第 1 至 6 节顺着这条请求读到回答结束。手边有服务时，可以先跑第 7 节的换图实验，再按第 8 节的六处源码逐步跟踪。

> 本文以 DeepSeek-V4.1-Flash-1214 为例。数字来自[三组历史服务记录的字段摘录](stream-samples.csv)。源码按 [SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) 的 [`7c06e90c63`](https://github.com/sgl-project/sglang/commit/7c06e90c63902862e3e6826a4816632ead307cac) 讲解。为看清先后关系，主线选普通图文聊天、视觉和语言模型在同一套推理进程中运行、流式返回、关闭投机解码。先假设没有可复用的结果，输入一轮能读完。不同部署可以有多个前端或多个推理进程。

## 1　图文请求的消息格式

实际用的图片宽 640、高 320，整张都是红色。测试用英文把输出限定为 `RED` 或 `BLUE`。下面保留了消息的结构，省略了很长的图片字节。可运行版本在第 7 节。

```json
{
  "model": "dsv41-1214",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
      {"type": "text", "text": "What is the color of the image? Answer only RED or BLUE."}
    ]
  }],
  "temperature": 0,
  "thinking": {"type": "disabled"},
  "max_tokens": 32,
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

客户端把这段消息发到 `POST /v1/chat/completions`。这里有三个值得观察的地方。

- **先图片，后文字。** `content` 是有顺序的列表。换成“图 A、文字、图 B”，服务也得保留两张图各自的位置。
- **图片有单独的字段。** Base64 把 PNG 文件编码成可放入 JSON 的字符串。服务看到 `image_url` 就按图片处理。若把这一大串字符粘进 `text`，分词器可能会逐段读取这些字符。
- **请求发一次，响应可以分多次抵达。** `stream` 让客户端边收边显示，`include_usage` 让它有机会在末尾读到开头那张表。这里的 32 是生成上限，不限制输入图片占多少位置。

### 聊天模板与媒体列表

聊天接口按模型的**聊天模板**整理消息。模板规定用户和助手的边界、图片标记放在哪里，以及从哪里开始让助手接话。可以把整理后的结果简写成下面两行。

```text
提示词     用户开头  [图片]  What is the color ...  助手开头
媒体列表   第 1 张图片 → 红色 PNG
```

上面是示意，真实模板有自己的特殊符号。模板里的一个图片标记，对应媒体列表里的一张图。分词器再把文字切成模型能处理的单位，每个单位叫一个 **token**，词表给它一个整数编号。例如英文单词可能有一个编号，也可能被拆成几个编号。

SGLang 前端的 `TokenizerManager` 负责把这两路输入组织好。它会调用模型对应的图片处理器，检查图片标记数和实际图片数。若模板里有两个标记，却只收到一张图，这一步就能发现问题。

前端此时知道图片插在什么地方。要安排后面的文字，还得先算出这张图占多少个位置。

## 2　640 × 320 图片的 202 个输入位置

这个模型先把图片切成小方块，每个方块叫一个 **patch**。视觉编码器读取这些小块，再把相邻位置的信息合并，交给语言模型。两个模型处理的行数因此不同。

### 图片缩放与补边

640 × 320 只有 204,800 个像素，低于这份配置的最小像素数 295,936。预处理器先按比例估算目标大小，再把画布的宽和高向上取到 14 的整数倍，这样每边都能切成完整的小块。

本例得到宽 770、高 392 的画布。原图的宽高比是 2∶1，放大到宽 770 时，内容高 385。剩下 7 行用灰色填满，上面补 4 行，下面补 3 行。**原文件是纯红色，交给视觉模型的像素里却有灰色。**

![左侧每格是一块，右侧放大最右列的首尾两块，顶部有四行灰像素，底部有三行。](plates/06b.png)

*图 2　按本例预处理后的像素分布绘制。白线是为了读图加的网格，输入里没有这些白线。*

<details>
<summary>770 × 392 画布的尺寸计算</summary>

面积要乘以 295,936 ÷ 204,800。若宽和高同时乘以同一个比例，面积会乘上比例的平方。所以边长要乘以这个面积比的平方根，约为 1.202。

按代码取整数，先得到宽 769、高 384。宽度向上取到 55 × 14 = 770，高度向上取到 28 × 14 = 392。再按原图比例在画布内缩放。剩下的 7 行分到两边时，上边距为 `round(7 / 2) = 4`。

这是本例的计算。特别大的图片还要受图像位置预算限制。可查 [尺寸规划](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L94-L116)、[缩放和边距](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L155-L176)、[1214 视觉配置](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_preprocess.py#L41-L48)。

</details>

### 视觉编码器的 1,540 个图像块

每块有 14 × 14 个像素。画布从上到下排出 392 ÷ 14 = 28 行，从左到右排出 770 ÷ 14 = 55 列，合计 **28 × 55 = 1,540 块**。

如果在调试器里看到 `[1540, 3, 14, 14]`，可以逐项读成“1,540 个小块，每块有红绿蓝 3 个通道，每个通道 14 行、14 列”。这样按多个维度排好的数字就是张量。

### 语言模型的 202 个图像位置

对齐层把每个 3 × 3 小块区域的特征合在一起。边缘未满 3 个的也算一组，所以 28 行变成 10 排，55 列变成 19 列。

| 图像段里的内容 | 数量 |
| --- | ---: |
| 10 排，每排 19 个内容位置 | 190 |
| 每排后面加一个换行位置 | 10 |
| 整张图的开始和结束标记 | 2 |
| **图片在提示词中占的位置** | **202** |

开头的 222 来自接口的 `usage.prompt_tokens`。按这次请求的统计口径，扣掉图像段还剩 **222 − 202 = 20**，包括问题和模板等内容。仅凭这条用量记录，无法还原图片前后各有几个 token。换服务时还要留意，[聊天接口](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/serving_chat.py#L1912-L1920)可以按模板适配器的设置[扣除不计入用量的位置](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/chat_encoding_adapters.py#L191-L192)。

这里有个时间顺序上的细节。光看网格尺寸就能算出 202。图片还没进视觉模型，前端就能把模板里的一个标记展开成 202 个位置。原先的一个标记被这 202 个编号替换，序列净增 201 个位置。

<details>
<summary>竖图的 211 个位置与 9 个额外换行</summary>

竖图的网格是 55 行、28 列，仍有 1,540 块。合并后是 19 排、每排 10 个内容位置，换行从 10 个变为 19 个。所以总数是 19 × (10 + 1) + 2 = **211**。

[入门篇](https://github.com/AkiYangDev/sglang/issues/52) 用的是另一张处理后网格为 34 × 46 的图，得到 206 个位置。三种输入使用同一条计数规则。

</details>

## 3　请求入队与批次调度

前端把整理好的请求交给调度器（Scheduler）。两个组件运行在不同进程，传递数据的过程叫进程间通信，常写作 IPC。代码里可以从 `TokenizedGenerateReqInput` 这个对象认出这次交接。

| 随请求传递的信息 | 用途 |
| --- | --- |
| 请求编号 `rid` | 多个请求一起运行，返回时仍知道结果属于谁 |
| 输入编号序列 `input_ids` | 按顺序列出文本 token 的编号和图片占位编号。某个编号在序列中的下标才是它的位置 |
| 多模态输入 `mm_inputs` | 找到图像数据、网格大小和它在提示词里的起止下标 |
| 采样参数、流式选项 | 决定接下来怎样选词、何时停止和返回 |

为了说明位置，假设模板在图片前放了 3 个编号。下标从 0 开始，图片就占 **3 到 204**，首尾都算上，即 204 − 3 + 1 = 202。紧跟在图片后面的文字从 205 开始。这里的 3 用于手算，历史用量记录没有给出图片的实际起点。

![从下标 3 开始，提示词的 127 和 128 对应图片的 124 和 125。](plates/06c.png)

*图 3　读同一列，上面是整条请求里的位置，下面是相对于图片开头的位置。浅色区域是图片。红线是假设每块最多读 128 个位置时的分界，算例在本节末尾。*

**占位编号还承担着区分图片的任务。** 如果把红图换成同尺寸的蓝图，202 这个长度不变。调度器做前缀匹配时还需要知道图片内容变了。它用和图像身份有关的编号序列标记这些位置，送入模型时再准备一份模型能够识别的图片标志。原理和例子见[图像输入与拼接](https://github.com/AkiYangDev/sglang/issues/53)。

拿下标 3 举例。调试时会看到三种不同的值。

- **位置**是 3，说明这是整条输入的第四行。
- **占位编号**是 `input_ids[3]` 里的一个整数。换成蓝图，这个整数可以变化，位置仍然是 3。
- **输入向量**是模型在这一行真正读到的一组数。第 4 节拼接时，图像段的第 0 行会落在这里。

给图片预留 202 个位置，只确定了要往哪里填。即使两张图的占位区间完全一样，填进去的内容也可以不同。

### 调度器的计算预算

假设红图已经到达，旁边还有一条正在写长回答的文字请求。后者只需再往前生成一步，红图却还有整段输入要读。服务可以把若干请求放在一起运行，这一组叫一个批次（batch）。

调度器查看可以复用多少历史状态、本轮还能接收多少新位置、设备上还有多少可用空间，再决定让哪些请求运行。红图可能本轮就被选中，也可能继续等待。具体顺序取决于调度策略和当时的负载。

第一次读模型输入叫 **预填充（Prefill）**。SGLang 里经常看到 `EXTEND`，意思是在已有上下文后继续补读一段。没有可复用前缀时，这一段可以从第一个位置开始。

<details>
<summary>按 128 个位置分块时的图像切片</summary>

继续用图片占下标 3 到 204 的例子。把 128 当作教学用的分块长度，假设允许分块、没有其他请求占用本批。

| 本轮读的提示词下标 | 图内行号 | 图像行数 |
| --- | --- | ---: |
| 0 到 127 | 0 到 124 | 125 |
| 128 到 221 | 125 到 201 | 77 |

第一块中有 3 行前文。第二块先接上剩余的 77 行图像，再读 17 行文字和模板。125 + 77 = 202。

视觉编码器可以先算出整张图。分块控制的是语言模型这一次读哪几行。中间块还没读到问题末尾，不应把它当成一条已经可以回答的完整请求。具体切片见[分块示例](https://github.com/AkiYangDev/sglang/issues/53)。

</details>

## 4　视觉编码与图文向量拼接

选好批次以后，调度器把任务交给模型执行代码。此时要把像素变成和文字一样宽的数字行，再交给语言模型。

**先算图片。** 若图像向量缓存里没有这张图的可用结果，视觉编码器（ViT）就读取 1,540 个小块。它先把各个小块转换成一行行数字，再通过多层注意力让每个位置参考整张图里的其他位置。对齐层把相邻位置合成 190 行内容，调整每行宽度，最后按第 2 节的规则加换行和首尾标记，得到 202 行。

**再把图和字放进同一张表。** 文字通过词表编号查到一行数字，图片通过上面的计算得到一行行数字。这样的数字行叫嵌入向量（embedding）。用 D 代表每行有几个数，输入语言模型前能看到下面的变化。

| 阶段 | 本例的行数与形状 |
| --- | --- |
| 刚切好的像素块 | 1,540 块，各有 3 × 14 × 14 个像素通道值 |
| 合并、对齐后的图像内容 | 190 行，每行 D 个数 |
| 完整图像段 | 202 行，每行 D 个数 |
| 加上问题和模板，按原顺序装好 | 222 行，每行 D 个数 |

这里沿用上面的手算假设，整段一次读完，所有位置都计入用量。实际一批里可能还有别的请求，以及为了计算对齐而补出的行。

回到图片从下标 3 开始的例子。程序把 202 行视觉向量写进第 3 到 204 号位置，保留前后文字。第 205 号位置仍是问题的一部分。至此，模型可以在读到“颜色”对应的文字时，参考前面那些描述图片的向量。

<details>
<summary>CPU 与 NPU 的预处理分工</summary>

HTTP 处理、请求编排和调度决策主要由主机 CPU 完成。视觉模型和语言模型的矩阵计算在推理设备上运行。中间的图像缩放和切块有多种实现。

例如本版本在 Ascend 上选 PIL 预处理、关闭预处理缓存时，可由 CPU 缩放、补边和切块，保留每个像素的字节值。执行模型时再把这些值转换到训练用的数值范围。若启用设备缩放，前端也可能传原始 RGB 数据和缩放计划，让推理端完成剩下的工作。传输中还可能使用共享内存或设备句柄。

因此，看到 `uint8` 只能说明数值以字节存储。还得看是否带有缩放计划，才能判断里面是整张原图还是切好的小块。见 [后端选择](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L37-L56)、[PIL 字节路径](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L379-L394) 和 [设备侧准备和编码](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L33-L64)。

</details>

## 5　预填充后的首次采样与后续解码

语言模型读完整段图文后，会为接下来可能出现的词表编号计算分数，代码里常叫 `logits`。根据分数和生成参数选出一个编号，叫采样（sampling）。本例把温度设为 0，按贪心方式选取当前得分最高的候选。

**对本文这种普通生成请求，最后一块 Prefill 的结果就可以用来选出第一个输出 token。** 随后的生成阶段叫 Decode。它利用已经读过的内容，继续预测后面的 token。

用一条假设分词结果的长回答，把两步分开看。

| 这一轮 | 模型新增读入 | 可以据此选出 |
| --- | --- | --- |
| 完成 Prefill | 图片和完整问题 | “红” |
| 第一次 Decode | 刚生成的“红” | “色” |
| 下一次 Decode | 刚生成的“色” | 结束标记 |

这是便于说明的中文例子。实际英文答案 `RED` 的分词和内部停止编号，要看真实输出 ID 才能确定。

每次 Decode 能接着往下算，是因为语言模型保留了此前各位置的注意力状态，常叫 **KV 缓存**。图片提供的信息已经在这些历史状态里。普通 Decode 不需要重新打开 PNG，也不会为了下一个字再跑一次视觉编码器。

生成过程中，服务会检查停止条件。遇到结束标记、匹配停止字符串，或者到达生成长度上限，都可能让请求结束。若这一轮还没结束，请求可以继续参与后续批次，其他新请求也可以在中途加入。

### 重复请求中的缓存复用

| 复用的对象 | 命中后省去的工作 |
| --- | --- |
| 图片预处理结果 | 少做相应的解码、缩放或切块 |
| 图像嵌入向量 | 跳过这张图的视觉编码和对齐，仍要把需要的行放对位置 |
| 语言模型前缀 KV | 少读从开头起已经连续匹配、可复用的那部分输入 |
| NPU 执行图 | 再次运行兼容的计算安排，减少主机逐项提交的开销 |

把红图换成同尺寸的蓝图，不能直接拿红图的向量回答。两张图却可能使用同一份执行图。还有一种情况，图片本身没换，但在图片前面加了不同的文字，连续前缀会提前结束，图像向量仍有机会单独命中。是否真正命中还取决于配置、缓存键和条目是否仍在。

[三层缓存](https://github.com/AkiYangDev/sglang/issues/58)记录了同一张图连发三次的过程。第二轮前端还在切图，视觉编码器已经可以跳过这张图。

## 6　反分词与流式返回

现在回头看第 1 节的连接。客户端一直等着这条请求的响应。设备计算出来的是编号，客户端要显示的是文字，中间还有三步。

1. **推理进程整理输出。** 把这一批各请求的编号、请求身份和结束状态等交给输出模块。一个批次里混着多条请求，结果里也保留区分它们的信息。
2. **反分词进程还原文字。** `DetokenizerManager` 按请求保留解码进度，把编号还原成可以显示的文字。有时需要等后面的编号才能还原一个完整字符。
3. **前端送回对应连接。** `TokenizerManager` 按内部请求编号 `rid` 找到等待中的请求。聊天接口把新增内容编码成流式事件发给客户端。生成还可以继续，客户端已经能够显示前面收到的字。

这种流式传输常叫 SSE，客户端会陆续读到以 `data:` 开头的事件。下面按常见顺序写出关键字段，省略无关字段。这里展示的是协议示意，历史记录只保存了拼接后的正文和统计值。

```text
data: {"choices":[{"delta":{"role":"assistant","content":""}}]}

data: {"choices":[{"delta":{"content":"RED"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: {"choices":[],"usage":{"prompt_tokens":222,"completion_tokens":2,"total_tokens":224}}

data: [DONE]
```

**字母数、生成 token 数、接收的事件数是三种计数。** 一个 token 可以对应多个字母，结束相关的特殊编号也可能被计入生成用量，却不会显示在正文中。反过来，一个事件也可能带回多个 token 对应的文字。仅凭 `RED` 和数字 2，无法断定模型究竟把哪几个字母切在了一起。

### 首次采样、首段正文与响应结束

- **模型选出第一个编号。** 此时结果还要经过输出整理、反分词和传输。
- **客户端收到第一段非空正文。** 本文的示例脚本从发出 HTTP 请求前开始计时，到首次读到非空的 `delta.content` 为止。只有角色的空事件不算。这也是[八卡服务对比](https://github.com/AkiYangDev/sglang/issues/50)采用的首段正文口径。
- **客户端收到 `[DONE]`。** `finish_reason` 解释这一条回答为什么停止，`[DONE]` 表示本次响应流结束。只想读到答案就提前断开，可能漏掉用量统计。

[八卡调度实验](https://github.com/AkiYangDev/sglang/issues/59)给出了一条同时记录首段和第二段的请求。第一个字出现得早，接下来仍可能停顿一段时间。

### 请求结束与缓存释放

正常完成时，调度端把请求从待继续计算的集合中移出，按缓存策略处理它占用的 KV 空间。前端在收到完成状态后清理请求编号对应的等待记录。已被缓存接纳的数据仍可保留，供下一次请求使用。

若用户中途按下停止，前端会监测断开并在适用时向调度器发出取消请求。清理要和已经提交的工作协调。客户端关掉连接、设备工作结束、缓存空间被复用，三者可以发生在不同时间。不能只看一次显存读数判断请求是否还在跑。

## 7　换图测试与三次请求记录

先看三次历史记录。三轮分别输入纯红、同尺寸纯蓝、原来的纯红，问题保持相同。下表列出的字段在 Ascend 910C、Ascend 950DT 和 H20 的三组既有回归中一致。三组使用的硬件和代码配置有差异，完整摘录见[九条样本](stream-samples.csv)。

| 发送顺序 | 正文 | 输入 token | 输出 token | 结束原因 |
| --- | --- | ---: | ---: | --- |
| 红图 | RED | 222 | 2 | stop |
| 同尺寸蓝图 | BLUE | 222 | 3 | stop |
| 原红图 | RED | 222 | 2 | stop |

先看中间一行。输入长度仍是 222，正文却变了。这正是我们希望保留的性质，**相同尺寸可以有相同的计算规模，模型仍然需要区分内容。** 第三行答对了，也不能单凭答案判断是否命中过缓存。要判断这一点，还需要缓存计数或视觉编码调用记录。

### 客户端复现步骤

准备一套支持 1214 图片输入的 SGLang 聊天服务。示例默认使用本机 30000 端口，按实际服务修改地址。客户端需要 Python 3 和 Pillow。下载 [trace_image.py](trace_image.py) 后，在脚本所在目录执行以下命令。脚本只发送三条普通请求，不需要准备图片文件。

```bash
python3 -m pip install Pillow
curl -sS http://127.0.0.1:30000/v1/models
```

先从返回结果的 `data` 列表中找到模型的 `id`。假设它是 `dsv41-1214`，接着运行下面这条命令。

```bash
python3 trace_image.py --base-url http://127.0.0.1:30000/v1 --model dsv41-1214 --events
```

查看事件顺序时保留 `--events`。要看首段正文耗时 `first_content_ms`，去掉它再运行。开启事件打印时，脚本先打印事件再记录时间，终端输出也会计入耗时。启用了鉴权的服务可通过环境变量 `SGLANG_API_KEY` 给脚本提供凭据，查询模型列表时也要按服务要求鉴权。

**先核对三次正文能否随图片变化，再看用量和结束原因。** 示例脚本只有读到 `[DONE]` 才打印这一轮汇总。若中途断开，会报告响应流未完成。不同模板、模型版本或生成策略都可能改变 token 数。三轮串行请求用来观察行为，样本量不足以做性能排名。

<details>
<summary>常见异常与排查方法</summary>

| 现象 | 检查项 |
| --- | --- |
| 服务报图片数量与占位符数量不同 | 检查消息的图片字段和模板展开结果，确认没有把图片当成普通文本 |
| 同一问题换图后输入长度变化 | 先看原始尺寸、方向、缩放后的网格和换行数，再看模板 |
| 蓝图也答 RED | 对比两次发送的图片字节、处理后的有效像素、图像身份和视觉向量。再核对拼接顺序和语言模型输出 |
| 接口很早就有数据，但很晚才显示答案 | 分开记录响应头、角色事件、第一段非空正文。再用服务端时间线划分排队、预处理、视觉编码和语言模型的耗时 |
| 正文正常，却没收到用量 | 确认开启了 `include_usage`，并检查客户端是否在 `finish_reason` 后提前退出，或忽略了 `choices=[]` 的事件 |
| 新图片的视觉编码很快，首段仍然很慢 | 核对有没有命中图像向量，以及计时是否还包含排队、长文本预填充、跨进程传输和流式输出 |

</details>

## 8　请求处理流程的六处源码

![六处源码对应的输入输出，从前端的图片标记到客户端拼接的 RED。](plates/06-fields.png)

*图 4　序号对应下方六处红框。D 表示语言模型每行输入向量的宽度。④ 只画红图这条请求，⑥ 的 RED 是把各段正文拼起来的结果。*

跟一次请求时，先记下第 ② 步的 `rid`。进入第 ③ 步后，同批可能有多条请求。找到这条请求在当前批次里的顺序，才能读对第 ⑤ 步返回的编号。下一轮重新组批，顺序可能变化。到第 ⑥ 步，再按 `rid` 核对正文回到了哪条连接。

下方六张截图取自同一提交。点文件名可以查看原始行号，手机上可以展开截图下方的文字代码。

### ① 图片占位符展开

入口从 [聊天接口](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/http_server.py#L2005-L2014) 到 [消息处理与请求组装](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/serving_chat.py#L2608-L2675)。前端随后在 [多模态处理入口](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L1954-L1985) 调用模型的图片处理器。这里先看未走预处理缓存、直接切块的分支。

[deepseek_v41.py 第 226–241 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/multimodal/processors/deepseek_v41.py#L226-L241)

![根据合并后的行列数留出完整图像段，红框标出第 231 至 233 行。](plates/code-6-deepseek_v41-226.png)

<details>
<summary>展开红框里的代码 · 第 231–233 行</summary>

```python
count = len(image_token_types(lh, lw))
start = len(tokens)
tokens.extend([self.image_token_id] * count)
```

</details>

- 第 227 行得到两套网格。这里的 `h, w` 是 28、55，`lh, lw` 是 10、19。
- 第 231 行数出 202 个位置。第 232 行的 `start` 是目前已经排好的位置数。第 233 行把代表图片的编号重复写入 202 次。
- 第 237 行把像素块放在 `feature`，第 238 行把图像范围记为两端都包含的 `(start, start + 201)`。图片内容和它应该放在哪儿，现在可以分别传递。

另一条 [复用预处理产物的路径](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/multimodal/processors/deepseek_v41.py#L314-L350) 也会生成同样结构的位置区间。只看到函数名里有 cached，不能断定这次已经命中缓存。

### ② 请求登记与转发

[tokenizer_manager.py 第 1506–1518 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L1506-L1518)

![发送单条请求并同时监测连接断开，红框标出第 1516 至 1518 行。](plates/code-6-tokenizer_manager-1506.png)

<details>
<summary>展开红框里的代码 · 第 1516–1518 行</summary>

```python
await self._send_with_disconnect_monitor(
    self._send_one_request(tokenized_obj), obj, request
)
```

</details>

第 1508 行的 `_tokenize_one_request` 包含上一张图中的处理。第 1510 行通过 `obj.rid` 找到这条请求的状态。红框中的发送逻辑把准备好的对象交给调度端，同时监测客户端连接。

顺着 [请求分发](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L3436-L3446) 可以看到 [进程间发送](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L1173-L1181)。发送后，前端在 [等待结果的异步循环](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L1519-L1525) 中陆续取回响应。等待期间，前端还能处理其他请求。

### ③ 调度器的批次循环

[scheduler.py 第 2649–2661 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler.py#L2649-L2661)

![普通调度循环先选批次再执行和处理结果，红框标出第 2657 至 2660 行。](plates/code-6-scheduler-2649.png)

<details>
<summary>展开红框里的代码 · 第 2657–2660 行</summary>

```python
# Launch the current batch
if batch:
    result = self.run_batch(batch)
    self.process_batch_result(batch, result)
```

</details>

第 2650 行做计划，第 2654 行取得本轮要执行的批次。第 2659 行运行整批，第 2660 行处理这批结果。就算客户端只发了一张红图，这个批次也可能同时容纳其他用户的请求。

这里特意选了普通循环，便于跟踪依赖。[重叠调度循环](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler.py#L2670-L2698) 可以让主机处理和设备计算交错进行。读性能时间线时，不要把图里并行发生的事件机械地相加。

想检查排队和分块，依次看 [进入请求队列](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler.py#L5072-L5093)、[连续前缀匹配](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/req.py#L1266-L1293) 和 [准备本轮 EXTEND 输入](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/schedule_batch.py#L870-L893)。想确认图片如何参与前缀匹配，看 [按图片身份填充占位区间](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/mm_utils.py#L240-L272)。

### ④ 视觉向量写入图像段

[模型输入入口](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/models/deepseek_v4.py#L5546-L5572) 先判断是否要处理多模态输入。在本文的 Ascend 路径中，普通 Decode 会跳过图片准备。条件里还排除了投机解码的目标验证阶段。

[vision_inputs.py 第 161–171 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L161-L171)

![先查文字嵌入表再覆盖本轮可见的图片位置，红框标出第 166 至 170 行。](plates/code-6-vision_inputs-161.png)

<details>
<summary>展开红框里的代码 · 第 166–170 行</summary>

```python
if spans:
    embeds = model.get_input_embeddings()(model_ids)
    for start, rows in spans:
        embeds.narrow(0, start, rows.shape[0]).copy_(rows)
batch.mm_input_embeds = embeds
```

</details>

- 第 161 行的 `None` 表示需要走通用实现。第 166 行遇到空列表时，表示本块没有要写的图片行。命中图像缓存但本块确实需要图片时，仍要把取出的行写进去。
- 第 167 行先给整批的位置查表。第 168 行拿到目标起点和视觉向量。第 169 行的三个参数依次是维度、起点、长度。
- 对只有这一条请求、整段可见、起点假设为 3 的例子，`narrow(0, 3, 202)` 选中第 3 到 204 行。批里前面若还有别的请求，写入起点要加上它们本轮占的行数。

这些行来自 [缓存查询与切片](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L117-L145)。若需要重新编码，继续看 [视觉模型和对齐层调用](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L33-L64)、[视觉块计算](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L102-L138) 和 [图像段拼装](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L19-L30)。

### ⑤ 从模型分数中采样 token

[tp_worker.py 第 853–866 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tp_worker.py#L853-L866)

![普通生成路径调用采样器得到下一个编号，红框标出第 861 至 866 行。](plates/code-6-tp_worker-853.png)

<details>
<summary>展开红框里的代码 · 第 861–866 行</summary>

```python
# For normal requests, sample the next token ids.
batch_result.next_token_ids = self.model_runner.sample(
    logits_output,
    forward_batch,
    uncommitted_output_ids=uncommitted_output_ids,
)
```

</details>

第 862 行把模型算出的分数和本轮执行信息交给采样器。返回的 `next_token_ids` 是一批请求各自的下一个编号。这里的复数不表示红图这条请求已经一次生成了整句。

对照 [中间分块判断](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L581-L598) 和 [普通预填充结果处理](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L646-L680)。读完完整输入后，服务把采样结果追加到这条请求的输出编号列表，随后 [检查停止条件](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/req.py#L1728-L1764)。仍未完成，就在后续批次里继续生成。

### ⑥ 反分词与请求匹配

[detokenizer_manager.py 第 443–455 行](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/detokenizer_manager.py#L443-L455)

![按请求解码编号并保留原来的请求身份，红框标出第 444 至 448 行。](plates/code-6-detokenizer_manager-443.png)

<details>
<summary>展开红框里的代码 · 第 444–448 行</summary>

```python
output_strs = (
    self._decode_batch_token_id_output(recv_obj, states)
    if len(recv_obj.rids) > 0
    else []
)
```

</details>

第 445 行使用保留下来的解码状态。第 451 行构造文字结果，后面几行把请求编号、结束原因和还原出的文字一起带回。即使红图请求和蓝图请求在同一批里，前端也能 [按 rid 找到各自的状态](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L4802-L4810)。

从调度端跟踪输出，可以看 [向反分词进程发送结果](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler_components/output_streamer.py#L346-L360)。再回到聊天接口，依次能看到 [角色和空正文](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/serving_chat.py#L4324-L4334)、[正文事件](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/serving_chat.py#L4375-L4391)、[用量事件](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/serving_chat.py#L4543-L4551) 和 [流结束标记](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/entrypoints/openai/serving_chat.py#L4572-L4577)。资源回收分别见 [调度端释放请求资源](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/scheduler_components/request_retirer.py#L98-L126) 和 [前端清理请求状态](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/python/sglang/srt/managers/tokenizer_manager.py#L5094-L5105)。

## 相关阅读

| 主题 | 相关文章 |
| --- | --- |
| 全图注意力 | [概念入门 · 用两个位置手算注意力](https://github.com/AkiYangDev/sglang/issues/52) |
| 跨块保留图像向量 | [位置、缓存与图像拼接](https://github.com/AkiYangDev/sglang/issues/53) |
| 多卡整图分发 | [多图打包与多卡并行](https://github.com/AkiYangDev/sglang/issues/54) |
| 换图后的执行图复用 | [融合与执行图回放](https://github.com/AkiYangDev/sglang/issues/55) |
| 融合算子的中间舍入 | [视觉算子与 BF16 精度](https://github.com/AkiYangDev/sglang/issues/56) |
| 视觉编码耗时与首段正文延迟 | [Ascend 910C 视觉路径](https://github.com/AkiYangDev/sglang/issues/49) · [Ascend 950DT 服务时间线](https://github.com/AkiYangDev/sglang/issues/50) |

| 定位视觉编码里的重复计算 | [MindStudio 时间线与融合前后对照](https://github.com/AkiYangDev/sglang/issues/60) |
| 首个 token 之后一次验证多个候选 | [投机解码中的位置与缓存](https://github.com/AkiYangDev/sglang/issues/61) |

<details>
<summary>数据来源与验证范围</summary>

- [九条摘录](stream-samples.csv)来自历史整模回归，保留设备、顺序、正文、用量、结束原因和是否收到流结束标记。分别选用 Ascend 910C 上包含前两层的 [#62103](https://github.com/sgl-project/sglang/pull/62103) 相关回归、Ascend 950DT 的 [#59860](https://github.com/sgl-project/sglang/pull/59860) 严格归约回归和 H20 CUDA 对照。各组的提交、设备及量化配置有差别。历史客户端把样本发往指定的数据并行进程，本文脚本让服务自行路由。
- 写作时在 CPU 上用固定版本的尺寸规划、PIL 字节切块、归一化和图像段拼装函数复核了网格与行数。拼装用的是可识别顺序的示例向量。202 由此算出，20 由总数减得。这里未重新运行整模，也没有用这些记录证明每个请求实际经过了哪一种预处理后端。
- 流式事件为教学示意。附带客户端在本地模拟服务上检查过多段正文、空角色事件、末尾统计和提前断流。截图按原始 GitHub 提交逐行核对，调整了显示范围，并加红框标注。
</details>
