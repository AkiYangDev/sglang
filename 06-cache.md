# SGLang 多模态缓存机制详解｜同一张图发三次，每次省了哪一步

同一张 2400 × 1700 的 PNG，连续交给 DeepSeek V4.1 三次。把 16 组记录按轮次取中位数，第一次处理用了 **271.36 ms**，第二次 **105.47 ms**，第三次只剩 **11.76 ms**。

每组三次请求，视觉编码器只在第一轮跑过。第二轮和第三轮都跳过了视觉编码，怎么还差了九十多毫秒？

把图像预处理结束的时刻也记下来，就能看出这段时间花在了哪里。

| 第几次发图 | 前端处理 | 后续组装至设备同步 | 全段耗时 |
| --- | ---: | ---: | ---: |
| 第一次 | 104.20 | 166.83 | 271.36 |
| 第二次 | **104.60** | 0.89 | 105.47 |
| 第三次 | **11.18** | 0.52 | 11.76 |

单位为 ms。取自 [SGLang #60711](https://github.com/sgl-project/sglang/pull/60711) 的 H20 记录，每列独立取 16 组的中位数。第一轮的后半段包含视觉编码。计时到视觉向量组装完成，尚未运行语言模型。[逐次记录](cache-timings.csv)

**第二次省了看图的计算，第三次还省了把原图加工成小块的工作。** 两份结果保存在不同的地方。这就解释了为什么同一次请求里，前端还在处理图片，后端却能直接拿到上次的视觉向量。

第一次接触多模态推理，可以先看第 1 至 3 节。第 4 节讲并发，第 5 节分析上表的实测数据。想动手可以直接做第 6 节的实验，第 7 节再对照红框读源码。

## 1　第一次算出来的东西，第二次还在吗？

沿用[上一篇的红图](https://github.com/AkiYangDev/sglang/issues/57)。第一次问“图里是什么颜色？”，第二次问“有没有文字？”，第三次问“颜色均匀吗？”。每次都把同一个 PNG 文件放在问题前面。

一张图片从文件变成模型的输入，沿途有三种值得留下来的结果。

| 在哪一步停下来 | 这时手里有什么 | 命中后能省什么 |
| --- | --- | --- |
| 前端处理完图片 | 按顺序排好的小块（patch）和网格尺寸 | 解码、缩放、补边、切块等工作 |
| 视觉编码器（ViT）读完图片 | 一排排数字，每一排对应模型的一个输入位置。这些向量称为 embedding | 为同一张图再跑一次视觉编码 |
| 语言模型读完一段输入 | 各层注意力为这段上下文算好的键和值（KV） | 重新计算相同开头所覆盖的那段输入 |

举个具体的数。上一篇那张 640 × 320 的红图切成了 28 × 55 个小块，共 1540 块。视觉侧把每 3 × 3 个相邻小块合并，边缘不够一组的也算一组，得到 10 行、每行 19 个图像位置。每行再加一个换行位置，首尾各一个标记，一共是 `10 × (19 + 1) + 2 = 202` 个位置。**1540 是切出来的块数，202 是这张图放进语言模型时占的位置数。** 两层缓存各自存的东西，连行数都可以不同。

先把第三层 KV 放到一旁。开头那组测试只经过前两层。假设请求依次到达同一组进程，缓存放得下这张图，中途没有清空。前端明确开启预处理缓存，采用 `reuse` 策略。

### 第一轮，前端只记下“见过这张图”

前端读入 PNG，算出一个用来查找的标识，称为**键**（key）。查不到结果，就把图解码、缩放、切块，交给后面使用。`reuse` 对初次单独出现的图片只记下这个键。本次用完后，前端不会为了下次请求而保留这批小块。

后面的视觉编码器有自己的缓存。它第一次算出这张图的向量，就可以把向量存下来。至此，前端知道“见过”，后端已经有了“结果”。

### 第二轮，前端要再做一遍，后端已经能复用

前端拿着同一个键来查，找得到上次的记录，却取不出小块。它得重新处理图片。这次发现图片又出现了，便把处理好的小块也留下来。这个决定叫**准入**，意思是算完以后是否值得占一块缓存空间。

随后调度器按图查到完整的视觉向量，检查行数一致后直接取用。所以第二轮最费时间的是前端。把视觉编码器再加速一倍，也省不下这 104.60 ms。

### 第三轮，前端第一次真正命中

这次前端能直接拿到小块和网格信息。命中仍然要做一些工作，比如从请求中读取数据、辨认是哪张图、给这一次的文本安排图像位置。后端也要把向量放到对应位置。这就是开头表里第三行仍有耗时的原因。

| 请求结束时 | 前端见过的键 | 前端保存的小块 | 后端保存的向量 |
| --- | --- | --- | --- |
| 发图前 | 空 | 空 | 空 |
| 发一次 A | A | 空 | A |
| 再发 A | A | A，刚写入 | A，已复用 |
| 第三次发 A | A | A，已复用 | A，已复用 |

这里的“写入”指这一轮刚把结果存好。“命中”指查找时已有可用结果。第二轮写入的那一刻，前端的命中次数仍然是 0。

## 2　把第二轮改成两张图，情况就变了

现在拿两张照片比较。第一轮只发 A，第二轮同时发 A 和 B，第三轮单独追问 B。B 第一次出场是在第二轮。

| 请求 | 查询前端缓存时看到什么 | 这一轮结束后留下的小块 |
| --- | --- | --- |
| A | A 从未出现过 | 空 |
| A 和 B | A 见过，B 初次出现，两张都没有现成的小块 | A、B |
| B | 已有 B 的小块，直接命中 | A、B |

为什么连 B 也留了下来？聊天客户端常会把历史图片和新图片一起发过来。只要本轮有一张老图，处理器就有理由认为这是一次连续对话，下一轮还可能带上新图。它把这个信号用于**整个请求**。因此，第二轮即使一张都没命中，也能同时写入两张。

如果业务每天只收到互不相同的单张照片，这个判断可以减少一次性图片挤掉常用图片的机会。反过来，若用户通常只追问一次，单图 `A → A` 刚写入就结束了，整段对话一次前端命中都没有。这个场景值得试一下 `all`，让首次处理的结果也有机会留下来。两种策略都要受容量限制。对应实现见[准入条件](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L440-L452)和[处理器单测](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/test/registered/unit/multimodal/test_media_artifact_processor.py#L413-L432)。

## 3　同一张图，换个问法还能用上次的结果吗？

### 先看图，再看图前面的话

假设用同一套模型和处理参数，分别给出以下三段输入。竖线只用来分隔内容。为了便于比较，假设每段文字在分隔处都有独立的 token 边界。

```text
甲    请看图  |  图片 A  |  图里是什么颜色？
乙    请看图  |  图片 A  |  有没有文字？
丙    只回答  |  图片 A  |  有没有文字？
```

**甲 → 乙。** 图没变，图前面的话也没变。除了复用图片本身的结果，语言模型还有机会复用一直到问题开头的 KV。

**甲 → 丙。** 图片仍然相同，可以复用图片的小块和视觉向量。但“只回答”出现在图片之前，语言模型读到图片时已经看过一段不同的文字。后面即使重新出现同一张图，普通前缀匹配也不能跳过分歧，接着用甲的那段 KV。

原因在注意力计算里。视觉编码器单独处理这张图，图本身没变，算出的向量就能再用。语言模型接收这些向量后，会让当前位置参考前面的输入。前文一改，后续各层算出的状态也可能跟着变。复用 KV 时，需要从头核对连续的一段输入。

### 205 个位置相同，为什么只复用 192 个？

用一组便于手算的数字。假定开头占 3 个位置，图片占 202 个，两个问题从位置 205 开始不同。位置从 0 算起。再假定允许这两次请求共享缓存，旧结果仍在，普通 Radix 路径按每页 16 个位置匹配。

![两行输入对齐，前 205 个位置相同。放大末尾两页，176 到 191 为完整一页，192 到 204 为下一页中剩余的 13 个图像位置。](plates/07b.png)

前 12 页正好是 `12 × 16 = 192` 个位置。下一页从 192 到 207，最后 3 个位置已经进入问题。按整页复用，第 13 页不能直接拿走。于是这次语言模型还得处理位置 192 到 204，一共 13 个图像位置。

**这 13 个位置对应向量表末尾的 13 行，和原图像素的行号无关。** 图像从位置 3 开始，减掉这个偏移，得到图内行号 189 到 201。如果已有 202 行完整向量，就取 `embedding[189:202]`，再接上新问题。语言模型要补算这一段，视觉编码器仍可能一次也不用跑。

这也解释了另一个现象。若可复用的 KV 已覆盖整张图，本轮需要处理的区间与图像没有交集，调度器甚至可以跳过对这张图的向量查询。看到 ViT 调用数为 0，要再查本轮到底有没有用到图像区间。[查找重叠区间](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/mm_schedule.py#L607-L628) · [按请求组装](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/mm_schedule.py#L1419-L1434)

<details>
<summary>两张不同的图片占位数相同，会误用同一段 KV 吗？</summary>

如果只拿图片占位符的编号和数量做比较，两张同尺寸的图确实可能长得一样。SGLang 还要区分图片身份。这个版本会根据请求条件，使用媒体前缀信息、按页验证所需的媒体信息，或者把图片身份并入缓存的命名空间。命名空间可以理解为先指定在哪本账里找，同样的编号在另一本账里不能直接通用。

例如部分会话路径会把整组图片的身份计入命名空间。换了末尾的一张图，连开头那段相同文字能否复用也要看所走的分支。上面 205 → 192 是单次普通分页匹配的算例。实际页大小、匹配模式、缓存隔离条件和已有内容都会影响结果。

[请求如何选择匹配方式](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/req.py#L1012-L1056) · [构造媒体页验证信息](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/mm_cache_proof.py#L34-L84) · [匹配时先检查媒体边界](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/mem_cache/radix_cache.py#L248-L266)

</details>

## 4　明明有两次 miss，为什么只算了一次？

把先后发图改成同时发图。第一个调用查 A 时，缓存是空的。它领走计算任务，留下一份可以等待的结果，代码里叫 `future`。第二个调用进来时，A 还没算好，它同样查不到成品，却可以等第一个调用完成。

![第一个调用计算 A，第二个调用在中途到来，等到第一个调用完成后读取同一份结果。两次 miss，一次 join，零次 hit。](plates/07c.png)

这里有三个计数。`misses` 增加 2，因为两次查找都没拿到现成结果。`singleflight_joins` 增加 1，因为一个调用等了别人的任务。`hits` 保持 0。即使算完以后决定不把 A 长期留下来，已经在等的那个调用也能拿到结果。

这种把同一个键的并发计算合成一次的做法叫 single-flight。两个调用要使用同一份预处理缓存，中间没有清空过，并且允许加入已有任务。两个请求若分给了不同的前端进程，彼此看不到这份 `future`。

调度器还有一处独立的去重。假设同一批里三处要用图，顺序是 A、B、A，三处都查不到向量。按图处理时，调度器可以只把 A 和 B 送给编码器，再按原顺序组装三份结果。**一次编码器调用可以处理两张图，而三个位置都能拿到结果。** 统计调用次数时，最好把每次实际送进去的图片数也记下来。[批内去重和编码](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/mm_schedule.py#L630-L689)

## 5　第二轮的 105 ms，具体优化了什么？

回到开头的大图。看改动前的记录，第一轮前端花了 110.67 ms，第二轮却花了 160.46 ms。差别就在第二轮需要把小块留下来。

一张 RGB 图片的每个颜色分量通常是 0 到 255 的整数，`uint8` 用 1 字节就能存。模型计算时使用的 BF16 浮点数每个占 2 字节。原版已经会把缓存里的小块压到 1 字节，只是写入前绕了一圈。

- **原版**先把像素归一化成 BF16 小块。发现要留存，再反推回整数、取整、转成 `uint8`。为确认转换没有损失，还要还原一次，逐项检查和原来的 BF16 是否一致。[反推与校验](https://github.com/sgl-project/sglang/blob/11d32700a86cf36bbd2726e8351a787731430002/python/sglang/srt/multimodal/processors/deepseek_v41.py#L41-L55) · [调用位置](https://github.com/sgl-project/sglang/blob/11d32700a86cf36bbd2726e8351a787731430002/python/sglang/srt/multimodal/processors/deepseek_v41.py#L247-L263)
- **`#60711`** 在切图前就知道这一次是否准备留存。需要留存时，CPU 直接把缩放后的 RGB 字节按小块顺序排好。等视觉编码器真正需要这些小块时，再在设备上转成计算用的数值。若已有视觉向量，这一步也能省下。[CPU 的两条路径](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L197-L218) · [设备端还原](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/models/deepseek_v4.py#L5347-L5356)

两版最终保存的都是 `uint8`。这次省下的是写入前对大批像素做的往返转换和校验。拿上一篇的红图算一遍，光小块就有 `1540 × 3 × 14 × 14 = 905,520` 个数。每多做一次全量转换，就得再处理一遍这些数。

![大图第二轮每个版本各 16 个实测点。原版中位数 161.35 ms，改动后 105.47 ms。](plates/07a.png)

图里每个点代表一组实验的第二轮。用前后两个计时点核对，前端处理从 **160.46 降到 104.60 ms**，后续组装至同步从 **0.91 到 0.89 ms**。整段中位数下降 **34.6%**。从这组记录可以把差异定位在前端，无法再从这两个计时点拆出每个算子的独立贡献。

### 真正连问三次，能省多少？

每组先把三轮耗时相加，再对 16 组取中位数。这样每个样本都是完整的三轮，保留了第一轮算图和第三轮读缓存的成本。

| PNG 尺寸 | 原版三轮合计 | `#60711` 三轮合计 | 降幅 |
| --- | ---: | ---: | ---: |
| 640 × 320 | 55.38 ms | 47.78 ms | 13.7% |
| 2400 × 1700 | 454.1 ms | 393.6 ms | 13.3% |

34.6% 比较的是两版第二轮耗时，13.3% 比较的是两版三轮总耗时。两者都只覆盖图片处理到视觉向量组装。如果关掉预处理缓存，或者用户很少追问同一张图，就很少走到上面那条写入路径。线上首字延迟还包括排队、语言模型计算等时间，需要单独量。

<details>
<summary>计时方法、对照版本和 288 条原始计时的复算方式</summary>

原始测试使用 H20、DeepSeek V4.1 视觉权重、FA3，CPU 单线程设置，图像处理后端 `auto` 选中 Rust。对比 [原版 11d32700a8](https://github.com/sgl-project/sglang/tree/11d32700a86cf36bbd2726e8351a787731430002) 与 [#60711 的 602cb49845](https://github.com/sgl-project/sglang/tree/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7)。本文复算已有记录，未重跑 H20。正文中的红图和自然语言问句用来解释过程，实际计时用固定随机 RGB PNG，图片标记左右各有 64 个文本 token ID，之后每轮末尾多一个 ID。

预处理预算 128 MiB，视觉向量缓存 100 MiB。每组开始前清空前端缓存并重建向量缓存，两版交替先后顺序，分别去掉 4 组预热。`reuse` 每种尺寸每版 16 组，每组依次发同一张图三次，每组只调一次视觉编码器。另有 `all` 每种尺寸每版 24 组，只测第一次写入。共 `2 × 2 × (16 × 3 + 24) = 288` 条。`all` 这批数据没有后两轮，无法用它比较两种策略的三轮总耗时。

`processor_ms` 计时覆盖 `process_mm_data_async`。`assembly_through_sync_ms` 从该调用返回算到设备同步完成，包括准备输入张量、`_get_chunked_prefill_embedding`、必要时的视觉编码和向量组装。`total_ms` 是首尾时间差。进程内直接调用，未经过 HTTP、跨进程传输、语言模型或 KV 前缀匹配。

把 [cache-timings.csv](cache-timings.csv) 和 [cache_report.py](cache_report.py) 存到同一目录，运行 `python3 cache_report.py`，只用 Python 标准库。找 `reuse 2400x1700` 两组，检查第 2 行和 `group total`。脚本同时给出组总耗时的 P95，按包含端点的线性插值计算。16 组样本足够逐个查看，不能拿来估计线上长尾。

</details>

## 6　不用模型，自己做四个小实验

在能导入 [SGLang 602cb49845](https://github.com/sgl-project/sglang/tree/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7) 的 Python 环境里，保存 [cache_probe.py](cache_probe.py)，运行下面这条命令。它只在 CPU 上调用真实的 `MultimodalPreprocessCache`，用一个字节代替一张图的处理结果。前端在一批键里判断有没有旧图的逻辑写在脚本的 `turn` 中，方便改动输入顺序。

```bash
python3 cache_probe.py
```

**实验一，连续三次 A。** 先看输出的前四行。

```text
action  seen entries hits misses evictions
A:skip 1 0 0 1 0
A:write 1 1 0 2 0
A:hit 1 1 1 2 0
```

`seen` 是当前记着多少个键，`entries` 是当前能拿出多少份结果。`hits`、`misses`、`evictions` 分别累计命中、未命中、淘汰次数。第一行的 `skip` 只表示没有保留这份结果。第二行已有一份结果，却仍是零命中。第三行才出现第一个 hit。

**实验二，A → A 和 B → B。** 找到 `mixed request`。中间一行应当出现 `A:write B:write`，下一行是 `B:hit`。把中间的 A 去掉再想一遍，B 就得靠自己第二次出现才取得写入资格。

**实验三，只给两个字节。** 采用 `all`，依次送入 A、B、A、C。第三次访问 A 让它变成最近刚用过的项。等 C 进来，最久没被用到的是 B，所以最后留下 A 和 C。这个淘汰规则叫 LRU。真实图片大小不同，一次写入可能要腾出好几份旧结果的空间。

**实验四，先不让第一个 A 完成。** 脚本在一次批量查询里连续申请两次 A，再让第一个完成。第二个能取到同一份结果。结尾应该看到下面两行。

```text
overlap: misses, joins, hits 2 1 0
PASS
```

这四组断言在本地使用上述提交的预处理缓存源码通过了。第四组控制的是先后顺序，便于稳定复现等待分支。它没有启动两个 HTTP 客户端，也没有运行视觉编码器。

### 换成服务后，怎么判断哪一步没省下来？

如果手头已有能启动的 DeepSeek V4.1 服务，先在原启动命令中加入下面两个参数，保留其他配置。这里用 128 MiB 方便和前面的实验对照。

```bash
--mm-preprocess-cache-size-mb 128 --mm-preprocess-cache-admission reuse
```

这个版本的 DeepSeek V4.1 处理器[支持预处理缓存](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/media_artifacts/base.py#L200-L214)。本文使用的 PNG 字节或 data URL 都符合[输入类型要求](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/processors/deepseek_v41.py#L266-L277)。处理器继承了 [0 MiB 的自动预算](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/processors/base_processor.py#L282-L290)。`reuse` 是默认准入规则，真正使用这层缓存还需要有可用容量。[参数说明](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/arg_groups/fields/mm.py#L174-L206)

| 遇到的现象 | 先查哪一处 |
| --- | --- |
| 同一文件发了三次还在切图 | 看启动日志里每个 tokenizer worker 分到了多少 MiB，再核对三次请求的进程、图片字节和处理参数 |
| 见过同一张图，结果数仍是 0 | 对照 `declined`（准入被拒次数）和 `size_bytes`（已占字节数）。一张图比单进程预算还大时，即使允许保留也放不进去 |
| 前端已命中，仍有 ViT 计算 | 核对是否还有新图、向量缓存是否淘汰、完整向量行数是否匹配 |
| ViT 没跑，首字仍然慢 | 先量前端耗时，再看排队和本次还需处理多少输入位置，尤其是图片前面的文字有没有变 |

128 MiB 是整个服务的前端预算。若开 4 个 tokenizer worker，每个进程分到 32 MiB，各自记录见过的键。举例说，A 连续三次分给进程 1、2、1，进程 1 第三轮看到的只是自己的第二次 A。这个版本还给每个实例设置了 8192 的条目上限。[预算分配与启动日志](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/processors/base_processor.py#L353-L395)

视觉向量缓存另有配置。此版本中 `SGLANG_VLM_CACHE_SIZE_MB` 默认 100，`SGLANG_VLM_HOST_CACHE_SIZE_MB` 默认 0。后者是接收被挤出向量的可选主机缓存，存的依然是向量。把读入提示和逐字生成分开部署时，专做生成的 Decode 进程在这里把两者都设为 0。调大前端切图预算不会增加 KV 页数。[变量定义](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/environ.py#L2148-L2150) · [初始化](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/mem_cache/kv_cache_builder.py#L610-L616) · [向量淘汰](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/mem_cache/multimodal_cache.py#L155-L192)

比较两次测试时，记下同一个实例测试前后的 [`stats()`](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L727-L740)，累计计数取差值。`clear()` 会清掉现存结果和见过的键，并换一代编号，避免清空前启动的旧任务又把结果写回来。累计命中次数仍然保留。[清空逻辑](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L464-L480)

## 7　源码精读

前七张截图取自 SGLang [602cb49845](https://github.com/sgl-project/sglang/tree/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7)。最后一张单独看 NPU 图回放。图片截自对应提交的 GitHub 源码页面，红框为后加的阅读标注。点击文件名可看完整上下文，手机上也可以展开每张图下的代码。

### 7.1　怎样认出同一张图

[identity.py 第 493–508 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/identity.py#L493-L508)

![identity.py，红框标出第 502 至 507 行，决定处理结果身份的四项信息](plates/code-7-identity-493.png)

<details>
<summary>展开红框内的代码（第 502–507 行）</summary>

```python
payload = {
    "content_digest": content_digest,
    "modality": modality,
    "processor_fingerprint": processor_fingerprint,
    "preprocess_kwargs": preprocess_kwargs or {},
}
```

</details>

第 503 行的 `content_digest` 标识内容。在本文普通 PNG 输入路径里，服务读取文件字节后计算摘要。只换文件名，字节不变，摘要相同。把同一张图重新编码一遍，即使肉眼完全看不出区别，文件字节也可能已经变了。[读取字节并计算摘要](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/identity.py#L328-L351)

第 504 至 506 行还放入媒体类型、处理器指纹和预处理参数。相同字节按不同规则处理，可能切出不同网格。第 508 行把这些信息按统一格式整理后再计算一次摘要，这才是处理结果的键。查到候选项时还要核实身份和可用性。[处理器指纹](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/identity.py#L630-L662) · [查找与检查](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/media_artifacts/base.py#L641-L661)

### 7.2　第一轮只记了什么

[preprocess_cache.py 第 416–425 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L416-L425)

![preprocess_cache.py，红框标出第 419 至 424 行，历史表为新键保存 None](plates/code-7-preprocess_cache-416.png)

<details>
<summary>展开红框内的代码（第 419–424 行）</summary>

```python
if key in self._seen:
    self._seen.move_to_end(key)
    return True
self._seen[key] = None
if len(self._seen) > self.max_entries:
    self._seen.popitem(last=False)
```

</details>

第 419 至 421 行查的是 `_seen`。老键移到末尾，返回 `True`，表示这次之前见过。第 422 行是理解整段的关键，给新键赋的值就是 `None`。这里只有名字，没有像素。第 423 至 425 行限制历史长度，新键这次返回 `False`。

真正能直接交给调用者的结果在另一张表 `_entries` 里。代码先查它，验证通过才加一次 `hits`。查不到可用结果时，才会记录这次访问。[两张表的查询顺序](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L607-L628)

### 7.3　B 第一次来，凭什么跟 A 一起留下

[base.py 第 540–558 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/media_artifacts/base.py#L540-L558)

![base.py，红框标出第 541 至 543 行，整条请求如何判断有没有见过的图片](plates/code-7-base-540.png)

<details>
<summary>展开红框内的代码（第 541–543 行）</summary>

```python
request_seen_any = len(load_indices) < media_count or any(
    probe.hit or probe.seen_before for probe in probes.values()
)
```

</details>

第 541 行处理提前找到结果的情况。有的输入已经通过可信摘要查到结果，无需再读取，所以剩下要加载的数量小于图片总数。[提前查找](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/media_artifacts/base.py#L510-L529)

第 542 行的 `any` 只要求有一张图命中或曾经出现。代入第二节的 A 和 B，A 给出 `seen_before=True`，于是整个请求的 `request_seen_any=True`。顺着看到第 555 至 558 行，处理 B 时也把这个值传给 `admits`。这就解释了 B 自己还是新图，`retain` 却能为真。最后能否放入还取决于[结果大小和当前缓存代次](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L386-L414)。

### 7.4　哪一行决定要不要先转成 BF16

[deepseek_v41.py 第 229–244 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/processors/deepseek_v41.py#L229-L244)

![deepseek_v41.py，红框标出第 235 至 238 行，留存标记决定是否推迟归一化](plates/code-7-deepseek_v41-229.png)

<details>
<summary>展开红框内的代码（第 235–238 行）</summary>

```python
for entry in entries:
    feature, plan, h, w, lh, lw = self._patchify(
        entry.media, defer_normalization=entry.retain
    )
```

</details>

第 237 行把 `entry.retain` 传给 `defer_normalization`。在本文的 CPU 路径上，准备留存时先保持字节形式。看 [`_pack_rgb_patches`](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L129-L144)，补边后按网格把像素排成“第几块、颜色通道、块内行、块内列”。不用留存时，Rust 路径仍可以直接生成 BF16。

第 240 至 243 行处理另一件事。如果当前请求要把特征放到设备上，同时又需要在主机上留存，就先保留 CPU 版本，再移动本次要用的特征。不能从 `retain=True` 推出所有后端都执行同一种缩放。[设备缩放的独立分支](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/processors/deepseek_v41.py#L215-L224) · [选择留存的副本](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/processors/deepseek_v41.py#L70-L84)

### 7.5　第二个调用在哪里停下来等

[preprocess_cache.py 第 650–666 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L650-L666)

![preprocess_cache.py，红框标出第 655 至 658 行，第二个调用加入正在进行的任务](plates/code-7-preprocess_cache-650.png)

<details>
<summary>展开红框内的代码（第 655–658 行）</summary>

```python
else:
    future, generation = inflight
    self.singleflight_joins += 1
    results.append(
```

</details>

从第 655 行往上看，[第 626 至 643 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L626-L643)已经记了一次 miss。若同一个键还没有进行中的任务，当前调用创建 `future`，负责计算。如果已有可加入的任务，就走截图中的 `else`。

第 656 行拿到已有的 `future` 和代次。第 657 行增加等待次数。继续看到第 663 行，`should_compute=False` 表示这位调用者无需再算。负责计算的一方完成后，`retain` 只控制要不要执行 `put`，等待者仍会收到结果。[完成并通知](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L669-L696) · [等待结果](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/multimodal/cache/preprocess_cache.py#L718-L725)

### 7.6　只要最后 13 行，为什么要检查 202 行

[mm_schedule.py 第 630–649 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/mm_schedule.py#L630-L649)

![mm_schedule.py，红框标出第 638 至 643 行，从向量缓存取值并核对行数](plates/code-7-mm_schedule-630.png)

<details>
<summary>展开红框内的代码（第 638–643 行）</summary>

```python
cached = embedding_cache.get_single(item.cache_key)
if cached is not None:
    cached_embedding = cached.embedding
    cached_token_count = _embedding_token_count(cached_embedding)
    if cached_token_count == expected_token_count:
        hash_to_embedding[cache_key] = cached_embedding
```

</details>

第 630 行把图片键和期望行数组成一对，供本批次去重。第 638 行查询跨请求保留的视觉向量时传入的是 `item.cache_key`。前者区分本批中期望行数不同的项，后者只用图片键去取候选结果。

第 641 至 643 行检查取出的向量有多少行。对应第三节，`expected_token_count` 是整张图的 202，哪怕当前分块只与末尾的 13 行相交。行数不符就丢弃该项，把图加入待编码集合。通过检查后才按当前分块取行。

手算时最容易错一位。图像记录的终点 204 包含在内，切片终点则要排除。源码先把 204 加 1，再减去图片起点 3，切片终点就成了 202。起点是 `192 − 3 = 189`。用连续行号代替向量，在 CPU 上单独运行下面两个函数，也会得到 189 到 201 这 13 个行号。对照 [`_item_overlap` 和 `_slice_item_chunk`](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/managers/mm_schedule.py#L309-L336)。

### 7.7　205 怎样变成 192

[radix_cache.py 第 280–292 行](https://github.com/sgl-project/sglang/blob/602cb49845d9f8a12ecdf1fc27cc975cdbcfaeb7/python/sglang/srt/mem_cache/radix_cache.py#L280-L292)

![radix_cache.py，红框标出第 289 至 292 行，匹配长度按页向下取整](plates/code-7-radix_cache-280.png)

<details>
<summary>展开红框内的代码（第 289–292 行）</summary>

```python
matched_tokens = min(matched_tokens, len(self), len(other) - offset)
if page_size == 1:
    return matched_tokens
return (matched_tokens // page_size) * page_size
```

</details>

第 289 行先把匹配长度限制在双方输入范围内。第 290 至 291 行处理每页一个位置的情况，这时可以原样返回 205。第 292 行的 `//` 是整除。`205 // 16` 得到 12，乘回 16 就是 192。

这几行属于普通匹配分支。上方第 285 至 287 行的 bigram 模式用相邻两个 token 组成匹配单元，会先调整长度。排查自己的运行结果时要看实际执行的是哪一个分支。

### 7.8　NPU 图回放时，为什么还要拷一遍新图片

这张图取自 [SGLang #62103](https://github.com/sgl-project/sglang/pull/62103) 的独立 NPU 实现。它没有参与前面的 H20 测试。

[dsv41_vit_graph.py 第 327–338 行](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L327-L338)

![dsv41_vit_graph.py，红框标出第 333 至 338 行，复制新输入、切换位置表、回放并取出结果](plates/code-7-dsv41_vit_graph-327.png)

<details>
<summary>展开红框内的代码（第 333–338 行）</summary>

```python
    entry.patches.copy_(patches)
    if entry.grids != grids:
        self._switch_grid(tower, entry, grids, stream.npu_stream)
entry.graph.replay()
# Never expose the replay buffer to another image or the embedding cache.
return entry.output.clone()
```

</details>

这里的“图”指设备执行的一串计算操作。两张照片内容完全不同，只要[设备、数据类型、形状、执行流和每张图的长度](https://github.com/sgl-project/sglang/blob/0d39e59a2682c1bf983b2a676d7ec3346566ac06/python/sglang/srt/hardware_backend/npu/graph_runner/dsv41_vit_graph.py#L311-L321)等条件合适，仍有机会复用已经录好的执行过程。

第 333 行把**这一次的像素块**复制到固定输入缓冲区。第 334 至 335 行在网格变化时切换位置信息。第 336 行重新执行计算。第 338 行把输出复制出来，防止下一次回放覆盖前一张图留下的向量。

所以在性能记录里看到 `replay`，说明这次仍执行了图里的计算。要确认是不是省掉了整次视觉编码，应该看有多少张图片实际送进了编码器。

---

下一次遇到“同一张图怎么还这么慢”，可以把同一条请求的三项数据记在一起。**前端有没有直接取到小块，编码器实际收到了几张图，语言模型从哪个位置开始接着算。** 开头的第二轮，前两项分别是“没有”和“零张”。这两个答案放在一起，就知道下一步该量前端了。

延伸阅读　[一条多模态请求的完整生命周期](https://github.com/AkiYangDev/sglang/issues/57) · [图像输入与分块拼接](01-inputs.md) · [NPU 录图与回放](03-graphs.md)
