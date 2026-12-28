# 多模态请求的调度与首 Token 延迟优化

给 DeepSeek V4.1 发一张猫的照片，请它用英文描述画面。两组测试用同一台八卡机器、同一份模型和同一张 JPEG，只改了 SGLang 的两项调度设置。

单图 JPEG、并发 8 时，第一段文字从 **526.39 ms 提前到 240.43 ms**，整条请求也早了 **88.69 ms** 结束。一次只发一条时，第一段提前了 41.51 ms，完整回答却晚了 163.18 ms。

| 单图 JPEG | 首段到达 | 第二段到达 | 整个请求结束 |
| --- | ---: | ---: | ---: |
| 并发 1，默认 | 327.80 | 450.36 | 2043.85 |
| 并发 1，调整后 | **286.29** | **539.70** | 2207.03 |
| 并发 8，默认 | 526.39 | 657.20 | 2458.86 |
| 并发 8，调整后 | **240.43** | **510.49** | 2370.18 |

表里的时间都从客户端发起请求算起，单位为毫秒。每列取中位数，时间差用未取整的中位数相减后再保留两位小数。并发 1 每组 20 条，并发 8 每组 64 条。数据来自[八卡多模态服务对照实验](https://github.com/AkiYangDev/sglang/issues/50)中的两组 SGLang 记录。

调整组改了两处。先按一条请求经过的顺序看。

1. **读图文前**，`--enable-prefill-delayer` 让先就绪的进程在满足条件时多等几轮，给其他进程一起做预填充的机会。第 3 节对照八个进程实际做了什么。
2. **读完图文后**，`SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` 让调度器在这里先处理预填充结果，再提交下一批。第 4 节沿着同一个批次查结果返回的时刻。

这两项在实验中一起改变。下文把两个动作分开讲，表里的收益只能归给这组配置。测试使用八张 Ascend 950DT，关闭投机解码，每条请求固定生成 16 个 token。

## 1　客户端收到的第一段文字

下图选了调整组的一条真实请求。客户端每读到一段非空的回答，就记一次时间。最左边的 0 是发起请求的时刻。

![单条请求的流式到达记录。第一段在 253.74 ms 到达，第二段在 535.57 ms 到达，最后一段在 2386.47 ms 到达。](plates/08a.png)

这条请求的 **TTFT**（Time to First Token）是 253.74 ms。再等 `535.57 − 253.74 = 281.83 ms` 才收到下一段。前一段时间，屏幕上还没有回答。后一段时间，开头几个字已经出现，下文还没接上。

这里有三个时间点很容易混在一起。

- **模型选出第一个 token**。token 是模型使用的文字单位，可能是一个字、一个词，也可能只是词的一部分。
- **服务把编号还原成文字**。有时需要攒齐几个编号，才能解出一段完整文字。
- **客户端读到带内容的流式消息**。这次测试用这个时刻计算 TTFT。响应头、只说明发言角色的消息和空字符串都不计入。

这条请求恰好生成 16 个 token，客户端也记录到 16 段内容。换一个服务或语言，流式消息可以合并发送。下文用“第一段、第二段”描述客户端记录，用“第一个 token”描述模型结果。

### 客户端的计时起点和非空内容判断

[client.py 第 129–147 行](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L129-L147)

![client.py 红框标出第 135 至 139 行，首段时间只记录一次，每段内容的时间都保留](plates/code-8-client-129.png)

<details>
<summary>查看第 135 至 139 行代码</summary>

```python
if piece := delta.get("content"):
    first = first or now
    last = now
    parts.append(piece)
    row["content_ms"].append((now - start) * 1000)
```

</details>

[第 96 至 113 行](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L96-L113)先读单调时钟，再发起 POST。读到一行 `data:` 时先记下 `now`。第 135 行再判断解析出来的 `content` 是否有内容，符合条件才使用这个时刻。

第 136 行的 `first = first or now` 保留第一次的时间。第 137 行每段都会更新 `last`。第 139 行把每次到达的相对时间存进 `content_ms`，因此能还原上面的图。第 143 行算 TTFT。第 151 行才记录 [E2E，也就是整个请求的耗时](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L140-L151)。

发送前，[文件读取、Base64 编码和请求体构造](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L57-L93)已经完成。服务端接收和解析图片的时间仍在计时范围内。这条样本是[调整组 bench 记录](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-bench.jsonl)中 `single`、并发 8、`measure` 的第一条完成记录。它和开头表格的 64 条中位数是两个统计量。

## 2　图文请求的排队与组批

### 前端处理与调度排队

模型收到的输入有多长，光看问题的字数很难估计。同一句英文提示，换成三张不同尺寸的图片，服务报告的输入长度就从 228 变成了 2194。

| 本轮输入 | 图文合计的输入位置 |
| --- | ---: |
| 猫，单张 JPEG | 228 |
| 猫、狗、猫，三张小图 | 646 |
| 一张 2400 × 1700 的 JPEG | 1012 |
| 大图、竖图、宽图各一张 | 2194 |

前端先解析请求、处理图片，把提示词里的图片标记展开到需要的长度。文本、模板和图片位置都算在表里。[请求生命周期](https://github.com/AkiYangDev/sglang/issues/57)用一张红图算过这个过程。这里的猫图用了另一段提示词，输入长度以本次记录为准。

随后，请求进入调度器的等待队列。调度器每次从队列里选出一批可以执行的请求，交给设备计算。假设两张图同时发出，一张在前端多花了 20 ms，调度器就可能先看到另一张。排查时，如果只记录进入队列以后的等待时间，这 20 ms 就看不到了。

<details>
<summary>调度器源码　等待队列的入口和出口</summary>

[scheduler.py 第 4853–4864 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L4853-L4864)

![scheduler.py 红框标出第 4855 至 4857 行，请求进入等待队列](plates/code-8-scheduler-4853.png)

<details>
<summary>查看第 4855 至 4857 行代码</summary>

```python
self._prefetch_kvcache(req)
if self.uocr_runtime is None:
    move([req], self.waiting_queue)
```

</details>

这是同一服务负责读入和生成的普通路径。第 4853 行先检查队列限制。第 4855 行是 KV 预取入口，是否真的有数据可取取决于缓存配置。第 4857 行把请求移入 `waiting_queue`。第 4862 行记录进入队列的时间。

向后找到[第 6098 至 6107 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L6098-L6107)，调度器给本轮选中的 `can_run_list` 记录 `set_forward_entry_time`，再构造批次。对首次入队、没有重排回队的请求，这两个记录点可以用来观察从入队到获选的时间。设备何时开始运行还要看提交记录。

</details>

### 预填充的分块预算

**Prefill（预填充）**就是模型读入提示词的阶段。调度器组批时要给新输入安排计算，还要给模型留出空间，保存后续生成会用到的注意力数据，也就是 KV。队列里有请求，并不意味着本轮有足够的空间接收它。

这次每个负责注意力计算的进程，单轮分块预算是 4096 个位置。假设两条混合三图请求都分到同一个进程，且都要从头读。仅原始输入就有 `2194 × 2 = 4388` 个位置，超过预算。它们无法在这一轮都读完。实际切在哪里，还要看剩余空间、页对齐和已在运行的请求。

如果换成两条单图请求，加起来只有 456 个位置。两种情况下，监控里看到的等待请求数都可能是 2。**队列长度相同，排在前面的图文输入量能差近十倍。**

<details>
<summary>准入源码　从本地预算检查到多卡协商</summary>

[prefill_admission.py 第 1018–1035 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1018-L1035)

![prefill_admission.py 红框标出第 1024 至 1033 行，本地检查通过以后再协商是否启动预填充](plates/code-8-prefill_admission-1018.png)

<details>
<summary>查看第 1024 至 1033 行代码</summary>

```python
if (self.prefill_delayer_single_pass is not None) and (
    not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
        local_prefillable=True,
        running_batch=self.running_batch.batch_size(),
        max_prefill_bs=self.max_prefill_bs,
        max_running_requests=self.max_running_requests,
        waiting_queue_len=self.waiting_queue_len,
    )
):
    return _REJECTED[AddReqResult.OTHER]
```

</details>

[第 986 至 1003 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L986-L1003)检查请求数量、已有分块、输入长度和状态空间。截图里第 1018 至 1021 行处理本轮不能接收的候选。第 1026 行才把 `local_prefillable=True` 报给协商逻辑。这个值表示当前进程已经找到符合本地条件的候选。

第 1033 行的 `_REJECTED` 是这次尝试没有把请求加入当前批次。这里没有给客户端返回 HTTP 错误。后续还要看调度器下一轮的选择。

这次启动参数里写的是 `--chunked-prefill-size 32768`。启用注意力数据并行后，[参数处理代码](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/arg_groups/parallel_hook.py#L505-L515)将它除以 8，得到 4096。另一个参数 `--max-prefill-tokens` 本身就设为 4096。[计算预算的扣减](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L547-L562)还区分精确长度、按页取整和重算量。不能直接把两项配置相加。

</details>

## 3　八张卡上第一批图文请求的分布

本次测试使用 8 张 Ascend 950DT。注意力采用数据并行（DP），每个进程处理分给自己的请求。这些进程在并行组内编号为 0 到 7，记录里称为 **rank**。模型还有一些步骤需要大家一起参与。一个进程手里暂时没有新请求，有时也得跟着其他进程进入同步步骤。

下面是单独采集的两组调度记录。每组并发发出 8 条单图请求，各生成 2 个 token，表中按每个进程的执行顺序排列。红色的 `EXTEND` 是本次读入图文的步骤，`DECODE` 是读完后继续生成，`IDLE` 表示这个进程当时没有本地请求要算，仍参与组内同步。

![每个 rank 的执行顺序。默认组只有 rank 5 第一步处理图文，其余七个先执行 IDLE。调整组八个 rank 第一步均处理图文。](plates/08b.png)

先读左边的 **rank 5**。它第一步就拿到猫图，第二步已经在续写。再读 **rank 0**。它第一步走了空批次，第二步才开始处理自己的猫图。客户端同时维持八条请求，落到调度器上，这一批图文工作分成了两轮才开始。

右边的八个进程第一步都有图文工作，每个进程处理一条 228 个位置的请求。这里按第一步、第二步排列，同一列的动作无需在同一微秒开始。`IDLE` 也不能当作整张卡完全空闲的时长。[调度器对 IDLE 的说明](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L7121-L7128)

### 部分进程就绪时的等待

`--enable-prefill-delayer` 改变了启动预填充的时机。举一个与左图第一列对应的**示意**。按 rank 0 到 7 的顺序，每个进程报一个数。1 表示这轮有符合条件的输入，0 表示没有。

```text
进程编号        0  1  2  3  4  5  6  7
部分已就绪      0  0  0  0  0  1  0  0
全部已就绪      1  1  1  1  1  1  1  1
```

部分就绪时，立即开跑可以让 rank 5 先读。其余请求要是紧接着到，下一轮又要组织一次图文计算。另一种做法是给后面几条请求一点时间，让更多进程赶上同一轮。若其他请求迟迟不来，等待就会直接增加先到请求的延迟。

图中的步骤来自实际记录。上面两行 0 和 1 用来说明决策，采集文件没有逐轮记录这些协商值，也没有记录具体等了几轮。

<details>
<summary>协商源码　各进程上报状态，调度器判定是否继续等待</summary>

[prefill_delayer.py 第 329–344 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/prefill_delayer.py#L329-L344)

![prefill_delayer.py 红框标出第 336 至 341 行，从各进程的状态区分全部、全部未就绪和部分就绪](plates/code-8-prefill_delayer-329.png)

<details>
<summary>查看第 336 至 341 行代码</summary>

```python
if global_prefillable.min().item() > 0:
    prefillable_status = "all"
elif global_prefillable.max().item() == 0:
    prefillable_status = "none"
else:
    prefillable_status = "mixed"
```

</details>

[第 494 至 511 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/prefill_delayer.py#L494-L511)把本地状态收集到一起。第 329 行取出每个进程报告的第一项。第 336 行看最小值，最小值都大于 0 表示全部就绪。第 338 行看最大值，最大值为 0 表示没有一个就绪。剩下的情况记为 `mixed`。

没有可接收候选的进程也得参加这次协商。[本轮收尾时](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/prefill_delayer.py#L602-L616)，如果此前没调用过协商函数，就补报 `local_prefillable=False`。

[prefill_delayer.py 第 464–481 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/prefill_delayer.py#L464-L481)

![prefill_delayer.py 红框标出第 465 至 472 行，部分就绪时累计等待轮数](plates/code-8-prefill_delayer-464.png)

<details>
<summary>查看第 465 至 472 行代码</summary>

```python
if prev_delayed_count < self._max_delay_passes - 1:
    next_state = prev_state or _State()
    next_state = next_state.bump_delayed_count()
    return _NegotiateOutput(
        next_state=next_state,
        output_allow=False,
        output_reason="delay",
        **debug_info,
```

</details>

跟着 `mixed` 分支往下读。默认上限为 30，[这里的单位是轮次](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/arg_groups/fields/schedule.py#L280-L289)。假设一直处于部分就绪状态，且没有触发提前放行，第一次判断时已等轮数是 0。第 465 行判断 `0 < 29`，记一次等待，返回 `output_allow=False`。当已等轮数达到 29，第 30 次判断走到第 478 行，允许执行。期间若其他进程赶上，就重新按当前状态判断。

这次用[默认的 legacy 模式](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/arg_groups/fields/schedule.py#L317-L331)。全部就绪后仍有[空位和可选队列阈值检查](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/prefill_delayer.py#L405-L443)。另有[低 KV 使用量放行条件](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/prefill_delayer.py#L454-L462)。`--prefill-delayer-max-delay-ms` 属于[可选的队列比例策略](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/arg_groups/fields/schedule.py#L298-L316)，本次未启用。不能把 30 轮换算成固定的 30 ms。

</details>

## 4　预填充结果和下一批计算的先后顺序

### 第一个 token 来自最后一段预填充

轮到猫图执行时，视觉编码器先把图片变成一排排向量。模型把这些向量放进输入中给图片预留的位置，再把图文一起读完。对于这次普通生成请求，读到输入最后一个位置，模型就能给出下一个 token 的候选分数，采样后得到回答的第一个编号。

接下来有两件事可以做。一件是把这个编号交给输出流程，另一件是用它继续算后面的编号。**客户端拿到第一段文字之前，服务端可能已经提交了第二个 token 的计算。**

<details>
<summary>模型与输出源码　图片向量的落点和首个编号的写入</summary>

[vision_inputs.py 第 190–200 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L190-L200)

![vision_inputs.py 红框标出第 195 至 198 行，把当前分块需要的图像向量放进输入](plates/code-8-vision_inputs-190.png)

<details>
<summary>查看第 195 至 198 行代码</summary>

```python
if spans:
    embeds = model.get_input_embeddings()(model_ids)
    for start, rows in spans:
        embeds.narrow(0, start, rows.shape[0]).copy_(rows)
```

</details>

[DeepSeek V4.1 的模型入口](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/models/deepseek_v4.py#L5472-L5487)在 NPU 上转入这段实现。先按本轮输入范围找出需要的图片，处理[尚未得到向量的图片，再按请求切片](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L133-L169)。每份结果是一对 `(start, rows)`。前者表示这批输入里从哪一行开始放，后者是要放进去的图像向量。

截图中第 196 行先取普通输入向量。第 198 行从第 `start` 行起，选中与图片向量行数相同的一段，写入 `rows`。如果当前分块完全没有图片，`spans` 为空列表，跳过这次写入。第 190 行的 `None` 则表示固定区间路径不适用，转给通用实现。两种情况执行的代码不同。

[batch_result_processor.py 第 648–660 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L648-L660)

![batch_result_processor.py 红框标出第 654 至 658 行，预填充完成后写入回答的首个编号](plates/code-8-batch_result_processor-648.png)

<details>
<summary>查看第 654 至 658 行代码</summary>

```python
else:
    # req output_ids are set here
    req.output_ids.append(next_token_id)

    self._maybe_update_reasoning_tokens(req, next_token_id)
```

</details>

预填充的结果里已经有 [`result.next_token_ids`](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L549-L564)。输入较长时，一条请求可能分几轮才读完。[第 584 至 586 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L584-L586)和[第 634 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L634-L641)区分中间分块和完成输入的分块。普通单路生成走到截图第 656 行时，才把编号追加到请求的 `output_ids`。

后面经过[预填充输出处理](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L812-L824)和[流式发送入口](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L504-L518)，服务还要把编号还原成文字、编码为流式消息，再发回客户端。第 656 行和客户端的 TTFT 终点之间还有这段路。

</details>

### rank 0 的两次结果处理

设备执行计算时，CPU 可以准备下一批任务。SGLang 的重叠调度利用了这段时间。如果每次都等上一批完全结束、处理完输出才开始下一批，设备有时就得等 CPU。连续生成很多 token 时，让两边尽量同时工作很有价值。

代价出现在第一段回答上。默认路径里，CPU 可以先调用 `run_batch` 提交下一批，返回之后才处理上一批结果。如果上一批恰好算出了用户一直在等的第一个 token，这个编号也要等这次提交返回。

下面把两份原始 profiler 数据库里 rank 0 的主机调用画在同一把尺上。两边各自以**图文批次那次 `run_batch` 返回**为 0。此处的零点已经在请求中途。

![rank 0 主机调用。默认 0.06 ms 处理上一空批，4.32 至 150.28 ms 提交 Decode，150.37 ms 才处理图文结果。调整后 1.31 ms 处理图文结果，7.22 ms 再开始提交 Decode。](plates/08c.png)

默认组图中，最左边的灰色短线对应一次结果处理。图文批次提交返回后，**0.06 ms** 就开始了一次 `process_batch_result`。如果只找时间线上离它最近的结果处理，会以为首个编号几乎没等。

回到上一张图，rank 0 先执行了一个空批次。顺着提交次序给结果编号，就能看出这次处理的是谁。

| 默认组 rank 0 | 提交的批次 | 对应结果开始处理 |
| --- | --- | ---: |
| 第 1 次 | 空批次 IDLE | 0.06 ms |
| 第 2 次 | 猫图 EXTEND | **150.37 ms** |
| 第 3 次 | 续写 DECODE | 170.60 ms |

从 4.32 到 150.28 ms，主机正在提交续写批次。调整后，图文结果在 **1.31 ms** 就开始处理，主机到 7.22 ms 才提交续写批次。下一批仍然会执行，顺序换了。

把这个间隔在八个 rank 上各量一次，中位数从 **162.25 ms 降到 1.00 ms**。这里量的是主机提交返回到开始处理对应结果的间隔。设备在这段时间仍可能执行计算，结果处理内部也可能要[等拷贝完成](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L530-L537)。因此，这 161 ms 既不能当作设备空闲时间，也不能从开头的 TTFT 里直接扣掉。

### 调度循环中两处取结果的代码

[`pop_and_process` 的定义](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2627-L2630)只有几行。它从正在执行的批次队列左端取出最早放进去的一项，再把这项的批次和结果一起传给处理函数。上表按提交顺序配对的依据就在这里。

[scheduler.py 第 2666–2681 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2666-L2681)

![scheduler.py 红框标出第 2675 至 2678 行，当前批次提交后处理上一个批次](plates/code-8-scheduler-2666.png)

<details>
<summary>查看第 2675 至 2678 行代码</summary>

```python
# Process the last batch
if self.last_batch:
    if not process_last_batch_early:
        pop_and_process()
```

</details>

**默认顺序。** 第 2668 行调用 `run_batch(batch)`。第 2671 行把新提交的批次和结果放到队列末尾。第 2677 至 2678 行判断上一批有没有提前处理过。还没处理，就从队首取出上一批。这个位置在新一轮 `run_batch` 的后面。

[scheduler.py 第 2702–2713 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2702-L2713)

![scheduler.py 红框标出第 2704 至 2710 行，根据上一个批次的类型决定要不要提前处理](plates/code-8-scheduler-2702.png)

<details>
<summary>查看第 2704 至 2710 行代码</summary>

```python
if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
    if self.require_mlp_sync:
        last_batch_is_extend = last_batch.is_extend_in_batch
    else:
        last_batch_is_extend = last_batch.forward_mode.is_extend()
    if last_batch_is_extend:
        return True
```

</details>

**提前处理的条件。** `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` 打开第 2704 行的分支。上一批包含预填充时，函数返回 `True`。需要跨进程同步时，代码看的是已经同步过的 `is_extend_in_batch`。例如本地只跑空批次，其他进程却有预填充，各进程仍需要按一致的顺序往下走。

[scheduler.py 第 2639–2650 行](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2639-L2650)

![scheduler.py 红框标出第 2645 至 2649 行，提前处理时先从队首取出上一批](plates/code-8-scheduler-2639.png)

<details>
<summary>查看第 2645 至 2649 行代码</summary>

```python
process_last_batch_early = self.should_process_last_batch_early(
    self.last_batch
)
if process_last_batch_early:
    pop_and_process()
```

</details>

**调整后的顺序。** 第 2648 至 2649 行在[选择下一批](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/managers/scheduler.py#L2658-L2668)之前就取出了上一批结果。后面再经过第 2677 行时，条件为假，不会重复处理。本次改变的是预填充之后的交接顺序，正常的连续 Decode 仍可重叠执行。

<details>
<summary>原始数据库与事件配对方法</summary>

原始文件为[默认组 rank 0](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-r0.zip)和[调整组 rank 0](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-r0.zip)。两次都另发 8 条并发单图请求，每条只生成 2 个 token。正式延迟测试关闭采集，每条生成 16 个 token。两次采集没有共用的请求编号或时钟原点。

解压后在 MindStudio Insight 的 Timeline 中搜索 `step[EXTEND`，找到包住它的 `scheduler.run_batch`。从本次采集开头数这是第几次 `run_batch`，再找同序号的 `scheduler.process_batch_result`。用后者的开始时间减前者的结束时间。默认组 rank 0 两者都是第 2 次，调整组都是第 1 次。

这两份记录从完整批次边界开始，能按顺序配对。若采集从服务繁忙时的半个批次开始，先查有没有遗留的在途结果，优先用批次标识核对。[原始查询和配对代码](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/trace.py#L8-L59) · [默认组八个进程](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-stats.jsonl) · [调整组八个进程](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-stats.jsonl)

</details>

## 5　流式回答中各段文字的到达时间

回到关闭 profiler 的正式测试。对单图 JPEG 的每条记录，把 16 段内容各自的到达时间排开。先在默认组找出第 1 段的中位数，减去调整组第 1 段的中位数，再对第 2 段、第 3 段依次做同样的计算。

![单图 JPEG 的 16 段内容到达时间差。并发 8 的曲线始终为正。并发 1 首段提前约 42 ms，第二段落后约 89 ms，此后到第 16 段一直落后。](plates/08d.png)

红线是并发 8。第一段提前 285.96 ms，第二段仍提前 146.71 ms。到最后一段仍有 88.93 ms 的优势。黑线是并发 1。第一段只提前了 41.51 ms，到第二段已经晚了 89.34 ms。

![单图 JPEG 的蓝点是首段，红点是第二段。并发 8 时红点提前，两点间的停顿反而加长。](plates/08-content.png)

图的上半部分从发送请求开始计时。看最后两行，调整后红点从 657.20 ms 移到 510.49 ms。对等第二段的用户来说，它确实早到了。蓝点移动得更多，所以已经看到第一段的用户反而要多等一会儿。

下半部分改从每条请求的首段开始计时。先用第二段的时间减去首段，再取中位数。并发 8 时停顿多了 **136.28 ms**。上下两部分的中位数可能来自不同请求，图上两点之间的距离不能直接代替逐条计算的结果。

| 单图 JPEG | 首段到第二段的间隔 | 平均每个后续 token 的耗时 | 输出吞吐 |
| --- | ---: | ---: | ---: |
| 并发 1，默认 | 122.72 ms | 114.38 ms | 7.81 token/s |
| 并发 1，调整后 | **255.07 ms** | 128.21 ms | 7.06 token/s |
| 并发 8，默认 | 131.63 ms | 130.56 ms | 52.16 token/s |
| 并发 8，调整后 | **267.91 ms** | 142.02 ms | 54.03 token/s |

还可以把第一个间隔单独拿出来，看看后面 14 个间隔有没有一起变慢。对每条请求计算 `(第 16 段到达时间 − 第 2 段到达时间) ÷ 14`，再取中位数。

| 单图 JPEG | 第 2 段之后，默认 | 第 2 段之后，调整后 |
| --- | ---: | ---: |
| 并发 1 | 113.84 ms | 119.21 ms |
| 并发 8 | 130.81 ms | 132.28 ms |

并发 8 时，后面每段平均只多等了约 1.47 ms。最明显的变化集中在开头。第 4 节里，默认组在处理首个结果之前已经提交了续写，调整组先处理首个结果，续写留到后面。这个顺序可以解释首段提前、随后的停顿变长。那次采集每条只生成两个 token，不能据此把这里的 136.28 ms 全算给某一次提交。

“平均每个后续 token 的耗时”通常叫 **TPOT**。这里先对每条请求用 `(末段到达时间 − 首段到达时间) ÷ 15`，再取中位数。它把开头那次较长的停顿摊在了 15 个间隔里。只看这一列，很难注意到开头有约四分之一秒的停顿。

输出吞吐按整组输出 token 数除以总计时窗口计算。并发 8 时多条请求同时生成，单条请求的 TPOT 变长，整组吞吐仍可能上升。图上最后一个点和 E2E 的差值也会有一点差别，收完最后一段文字后还有流式结束消息。

<details>
<summary>十组图文输入的完整对照</summary>

表内均为毫秒，每格按“默认 → 调整后”排列。P50 是中位数。P95 取耗时从小到大排列的第 `ceil(0.95 × 请求数)` 个值，20 条样本时就是第 19 个。

| 并发与输入 | TTFT P50 | TTFT P95 | E2E P50 |
| --- | ---: | ---: | ---: |
| 1，单图 JPEG | 327.80 → 286.29 | 341.58 → 325.98 | 2043.85 → 2207.03 |
| 1，三小图 JPEG | 340.37 → 290.60 | 365.22 → 314.65 | 2084.12 → 2198.15 |
| 1，大图 JPEG | 414.94 → 368.11 | 463.66 → 395.71 | 2158.48 → 2326.22 |
| 1，混合三图 JPEG | 556.88 → 501.78 | 573.57 → 510.69 | 2294.55 → 2613.74 |
| 8，单图 JPEG | 526.39 → 240.43 | 593.42 → 253.89 | 2458.86 → 2370.18 |
| 8，三小图 JPEG | 573.10 → 274.62 | 590.42 → 290.70 | 2498.54 → 2405.51 |
| 8，大图 JPEG | 702.73 → 355.82 | 734.45 → 362.77 | 2726.54 → 2494.66 |
| 8，混合三图 JPEG | 1027.75 → 570.46 | 1056.15 → 604.44 | 2843.27 → 2710.13 |
| 8，单图 PNG | 527.97 → 242.78 | 577.40 → 261.43 | 2355.29 → 2161.66 |
| 8，大图 PNG | 714.62 → 373.33 | 756.56 → 381.45 | 2580.45 → 2292.21 |

并发 1 的四个场景整段回答都更慢，并发 8 的六个场景整段回答都更快。每组只覆盖固定输出 16 个 token 的请求。这里没有用 16 段曲线外推长回答的表现。

</details>

## 6　部署时的参数选择和对照测试

如果产品等整段回答完成后再显示，直接比较 **E2E**。这批固定输出 16 个 token 的测试里，两种并发给出了不同的选择。

- **并发 1** 的四种输入都更适合默认配置。单图 JPEG 调整后从 2043.85 ms 增到 2207.03 ms，慢了约 8.0%。
- **并发 8** 的六种输入都是调整组更快。单图 JPEG 从 2458.86 ms 降到 2370.18 ms，缩短约 3.6%。大图 JPEG 从 2726.54 ms 降到 2494.66 ms，缩短约 8.5%。

如果产品边生成边显示，还要看用户读完第一段后停多久。以并发 8 为例，若播报要求前两段间隔的中位数不超过 200 ms，默认组的 131.63 ms 符合要求，调整组的 267.91 ms 就超了。200 ms 是演示选择方法的假设值。

线上同时有零散请求和集中到达的请求时，先按实际流量分别复测。这里没有测并发 2 到 7，无法从两个端点推出切换配置的临界并发。

### 两个设置的四种组合

沿用已有的启动命令，每次重启只改两处。

- **提前处理结果**对应环境变量 `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL`。启动前用 `export SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` 开启，设为 `0` 关闭。
- **等待组批**对应命令行参数 `--enable-prefill-delayer`。开启时将它加到原启动命令末尾，关闭时移除。

| 组别 | 提前处理结果 | 等待组批 |
| --- | --- | --- |
| A　默认对照 | `0` | 不加 |
| B　先处理预填充结果 | `1` | 不加 |
| C　只调整组批等待 | `0` | 加 |
| D　两项一起开 | `1` | 加 |

本文的实测是 A 和 D。[默认组启动脚本](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/launch-sg-default.sh)和[调整组启动脚本](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/launch-sg.sh)都用了同一份视觉优化代码。B、C 是给新环境补做的两组对照。没有这两组，无法把 285.96 ms 分给两个开关，也不能把全部差值归给视觉算子。

实际测试时，先固定一张图片、同一段提示和输出长度。每组先预热，再分别跑并发 1 和业务常见并发。保留每条请求的流式时间戳，同时核对错误数、输入输出长度和缓存命中。再换多张大图、真实长回答和有间隔的到达流量。固定并发闭环里，前一条完成得越快，下一条也发得越早，和线上按固定时间到达的请求有差别。

- **A 对 B，C 对 D**。先看预填充结果前有没有插入下一轮提交，再看第一段、第二段和整段结束的时刻。若只是把等待移到了第二段，是否采用取决于产品呈现方式。
- **A 对 C，B 对 D**。记录每一轮实际读入图文的进程数、每个批次的输入位置数、等待队列耗时和 P95。若各进程本来就经常一起进入预填充，可以省下的空批次就少。
- **四组的设备执行顺序都接近，客户端仍然很慢**。把同一请求在服务入口、预处理结束、调度器入队、首次获选、结果发送的时间对齐。前端占得多时，再查图片解码、缩放和[多模态缓存](https://github.com/AkiYangDev/sglang/issues/58)。客户端和服务端不在同一台机器时，分别用本地时钟算时长，避免直接相减两台机器的时间戳。

### 离线复算

把 [ttft_report.py](ttft_report.py)、[800 条请求的时间戳](ttft-requests.csv)和[16 条进程记录](ttft-ranks.csv)保存到同一目录。在这个目录执行以下命令，Python 3.9 及以上即可，无需模型权重。

```bash
python3 ttft_report.py
```

找 `single`、`C=8` 的两行。`sg-default` 是默认组，`sg` 是调整组。`second` 是从请求开始算的第二段到达时间，`gap12` 是先对每条请求计算首段和第二段的间隔再取中位数。比如调整组 `510.49 − 240.43 = 270.06`，与逐条相减得到的 `267.91` 不同，因为两列中位数未必来自同一条请求。

输出中的 `after2` 对应第 5 节最后 14 个间隔的平均值，单位是毫秒。

最后两行是独立采集的主机间隔。

```text
sg-default  EXTEND first: 1/8, median host gap: 162.25 ms
sg          EXTEND first: 8/8, median host gap: 1.00 ms
```

<details>
<summary>实验环境、样本和原始文件</summary>

- 复用[同机对照实验的原始记录](https://github.com/AkiYangDev/sglang/tree/3e26bd81054323236e6b6e338527e3a35709b0bb/matched)，本文重新统计了其中的两组 SGLang 数据，没有重新压测。调度器和模型源码固定在 [SGLang 98dcd6e](https://github.com/sgl-project/sglang/tree/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a)，客户端与采集分析脚本固定在 [3e26bd8](https://github.com/AkiYangDev/sglang/tree/3e26bd81054323236e6b6e338527e3a35709b0bb/matched)。红框为 GitHub 源码页面上的阅读标注，截图下方保留可复制的原文。
- DeepSeek-V4.1-Flash-1214，8 × Ascend 950DT，CANN 9.3.0.P036 B226。注意力 DP8、每个注意力组 TP1，专家 EP8。8 个 tokenizer worker。上下文上限 8192，每个 rank 最多同时运行 16 条请求，页大小 128，分块预算 4096。两组都开视觉融合，使用 eager 执行，关闭投机、思考、前缀复用和跨请求图片缓存。
- 通过本机流式 HTTP 发送。温度 0，忽略提前结束，固定输出 16 个 token。并发 1 和 8 均为[闭环发送](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L162-L181)，一条完成后立即补下一条，不另限速。两组请求体摘要相符，逐项核对输入长度，每组 400 条正式请求，失败 0 条。预热、问答检查和性能采集均单独记录。
- [场景和样本顺序](https://github.com/AkiYangDev/sglang/blob/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/client.py#L225-L250)。每个配置包含并发 1 的四种 JPEG 各 20 条，并发 8 的四种 JPEG 各 64 条（正序、反序各 32 条），另有并发 8 的两种 PNG 各 32 条。正反序指场景运行顺序，单条请求内部的图片顺序不变。
- [默认组首轮](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-bench.jsonl)、[反序](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-repeat.jsonl)、[PNG](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-default-png.jsonl)。 [调整组首轮](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-bench.jsonl)、[反序](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-repeat.jsonl)、[PNG](https://raw.githubusercontent.com/AkiYangDev/sglang/3e26bd81054323236e6b6e338527e3a35709b0bb/matched/sg-png.jsonl)。合并时汇总请求后算分位数，吞吐的分母是各自计时窗口之和。CSV 里的 `window_s` 在同一轮每条记录上重复，复算时每轮只计一次。
- 图片按实际尺寸和格式进入前端。长输出、冷热缓存混合、流量突发强度以及不同版本的调度器，都可能影响取舍。原始测试没有给每个正式请求记录完整的服务端分段耗时，无法把客户端时间精确拆成预处理、排队、设备计算和网络各占多少。

</details>
