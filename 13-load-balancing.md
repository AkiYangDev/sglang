# 多模态混合请求的负载均衡与长尾延迟

四卡压测中，第 14129 号请求带了三张文档图，要求模型按顺序描述图片、抄出能看清的文字。输入 573 个 token，回答限定为 128 个 token。

按原来的任务顺序自动分发，等了 **7.74 秒**才看到正文，再过 2.19 秒就收完了。让每个发送请求的客户端固定使用同一个执行组，再跑一遍，**187 毫秒**就看到了正文，后面写完这段话仍花了 2.30 秒。

![请求 14129 在四种回放条件下的实测时间，橙色为首段正文之前，蓝色为首段正文之后](plates/tail-one.png)

图中“自动”指由服务逐条选组，“绑定”指每个客户端固定发给自己的组。四行都从客户端发出请求时开始计时。先看前两行，图片、问题和输出长度都相同，橙色这段相差 7.55 秒。再看后两行，把同一批请求打乱，自动分发只等了 349 毫秒，反而比绑定时早了 246 毫秒。

只把这三张图单独拿出来反复测，很可能看不到最初的 7.74 秒。复现这类问题时，除了保存图片和问题，还得保留同一时段的其他请求和发送顺序。

[一小时长测](https://github.com/AkiYangDev/sglang/issues/65)留下了 2,890 条记录，用来查慢请求集中出现的规律。另一次对照实验把每轮的任务清单按两种顺序和两种分发方式各跑一遍，共回放 672 条。上图来自这次回放。

## 1. 客户端记录的三个时刻

图文请求发到服务端后，要读图片、处理文字、选择执行请求的进程，等调度器把它排进一批计算。模型把输入读完，开始生成回答，客户端才陆续收到文字。

这段时间里，有些工作可以重叠。只看客户端能准确划出的，是下面三个时间点。

| 客户端记录 | 实际发生的事 |
| --- | --- |
| `t` | 准备发送已经组装好的请求 |
| `first` | 收到第一段非空正文 |
| `end` | 读完响应流 |

[测试客户端 · measure.py 第 68–78 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/measure.py#L68-L78)

![measure.py 红框标出第 73 至 77 行，收到非空正文才记录时间](plates/code-14-measure-68.png)

<details>
<summary>展开源码 · 收到非空正文才记录时间</summary>

```python
        if obj.get("usage"):
            u = obj["usage"]
        for ch in obj.get("choices", []):
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if ch.get("delta", {}).get("content"):
                last = clock()
                if first is None:
                    first = last
                events += 1
end = clock()
```

</details>

流式接口会分段返回回答。它可能先发角色信息，最后还会发用量统计。红框里第 73 行只接受带非空 `content` 的消息。第一次满足时记下 `first`，后续正文只更新 `last`。这样，收到一个空消息就不会提前结束计时。

日常说的“首 token 延迟”常缩写为 TTFT。token 是模型读写文字的单位。客户端一次可能收到几个 token，这次测试把首次看见正文的时间用作 TTFT。图片在[发出前已完成编码和请求体组装](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/load.py#L36-L71)，用户从本地选图到点击发送的时间不在这里。

<details>
<summary>用原始计时代码区分首段等待、后续生成和收完响应</summary>

[测试客户端 · measure.py 第 79–90 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/measure.py#L79-L90)

![measure.py 红框标出第 87 至 89 行，等待时间与后续生成间隔的起止点](plates/code-14-measure-79.png)

<details>
<summary>展开源码 · 等待时间与后续生成间隔的起止点</summary>

```python
assert done and finish and first and last, (done, finish)
n = u["completion_tokens"]
return dict(
    prompt=u["prompt_tokens"],
    output=n,
    cached=u["prompt_tokens_details"]["cached_tokens"],
    finish=finish,
    events=events,
    ttft_ms=(first - t) * 1000,
    tpot_ms=(last - first) * 1000 / (n - 1),
    e2e_ms=(end - t) * 1000,
)
```

</details>

- 第 87 行的 `first - t` 是图中橙色部分，包括传输、服务端处理和等待。
- 第 88 行用首段到末段正文的时间，除以输出数量减一，得到后续每个 token 的平均间隔，简称 TPOT。这批输出至少有 128 个 token。
- 第 89 行从发出算到响应流结束，得到端到端耗时，简称 E2E。图中蓝色段取 E2E 减 TTFT，包含最后一段正文到流结束的时间。

看某条请求的蓝色时长，可以用这条请求自己的两个数相减。整批的 E2E 中位数和 TTFT 中位数可能来自两条不同的请求，不能照此相减求蓝色段的中位数。

</details>

## 2. 长测里最慢的一批短回答

四张 Ascend 950DT 上运行 DeepSeek-V4.1-Flash-1214。八个客户端同时工作，每个客户端收完一条再取下一条，这种发送方法叫闭环压测。输入有照片、文档图和高清截图，每类都发单图和三图。短、中、长回答分别生成 128、512、1,024 个 token。

一小时内发出的 2,890 条请求全部完成。TTFT 中位数是 0.56 秒，P95 是 5.75 秒。把等待时间从短到长排，P95 就是排到约 95% 处的值。大部分请求很快，后面有一批明显慢得多，这一段就是长尾。

取 **5 秒**作为这次查日志的门槛，先把等待超过 5 秒的请求按回答长度分开。

| 输出 token 数 | 请求数 | 首段等待超过 5 秒 |
| ---: | ---: | ---: |
| 128 | 1,239 | **385** |
| 512 | 1,238 | 0 |
| 1,024 | 413 | 1 |

光看这张表，很容易把问题归到短回答上。把发送脚本也打开，128 个 token 的回答在一个循环里出现了三次。

[测试客户端 · steady.py 第 22–31 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/steady.py#L22-L31)

![steady.py 红框标出第 28 至 30 行，按序号分别轮换图片类型和生成长度](plates/code-14-steady-22.png)

<details>
<summary>展开源码 · 按序号分别轮换图片类型和生成长度</summary>

```python
types = list(itertools.product(FAMILIES, (1, 3)))
lengths = (128, 512, 1024, 128, 512, 128, 512)

def produce():
    for i in itertools.count():
        if deadline.is_set():
            return
        kind, n = types[i % len(types)]
        data = request(engine, kind, n, lengths[i % len(lengths)], 5000 + i, None)
        while not deadline.is_set():
```

</details>

源码截图里的红框标出要读的行，点击文件名能打开实验对应的 GitHub 版本。第 22 行把三类图片和两种张数配成 6 种输入。第 23 行按 **128、512、1,024、128、512、128、512** 循环安排输出。红框里的 `i` 每次加一，图片走到第 6 种后从头开始，输出长度走到第 7 项后从头开始。两套顺序每 42 条重合一次。

把输出 128 的请求挑出来，按它们在七项循环中的位置分组。

| 所在位置 | 前一项的输出长度 | 超过 5 秒的条数 | TTFT 中位数 |
| --- | ---: | ---: | ---: |
| 第 1 位 | 上一轮的 512 | 16 / 413 | 3.01 秒 |
| 第 4 位 | 1,024 | **369 / 413** | **5.53 秒** |
| 第 6 位 | 512 | 0 / 413 | 0.47 秒 |

第 1 位和第 6 位前面通常都是 512，两组中位数仍差了两秒多。继续按图片类型和张数拆开，能看到下面的分布。

![六种图文输入按三种入队位置分组，条形表示首段等待超过五秒的比例](plates/tail-slot.png)

看“文档 1 张”这一行。完整输入都是 207 个 token，输出都是 128 个。排在第 4 位的 68 条全部超过 5 秒，排在第 6 位的 69 条一条都没超过。换成“高清截图 3 张”，完整输入增至 2,553，第 4 位又是 69 条全部超过 5 秒，第 6 位仍是零。

这里的第 4 位是**客户端生成任务的次序**。八个客户端从公共队列取任务，取走后还要发送，服务端收到的先后也可能变化。相邻的两条请求可能去了不同的组。仅凭入队次序，还无法确定短请求等的是前面那条长回答。

<details>
<summary>在原始文件里找到七项循环中的位置</summary>

[长测记录](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/steady.jsonl)按完成先后写入。[生成器](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/steady.py#L25-L32)从编号 5000 开始给请求编号。计算位置时用 `(serial - 5000) % 7 + 1`。例如 5003 落在第 4 位，5005 落在第 6 位。直接按文件行号取余会把完成顺序当成入队顺序。

同类图片在[编码前会打一个小标记](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/load.py#L38-L46)，以区分请求。上图比较的是同类、同尺寸、同长度的请求。要比较完全相同的图文内容，使用后面的配对回放数据。

</details>

## 3. 八个客户端向四个组补发请求

这台服务里，注意力计算按数据并行分成四组。数据并行常写作 DP，组号叫 DP rank，编号从 0 到 3。每组有自己的调度器，负责决定手里的请求何时开始计算。模型的其他部分仍会跨卡协作。

[启动脚本](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/graph-serve.sh#L17-L21)用了 `--attn-dp-size 4` 和 `--max-running-requests 8`。这个版本在计算每个工作进程的运行上限时，把 8 除以 4，得到每组 2 条。

[SGLang · pool_configurator.py 第 1730–1736 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/model_executor/pool_configurator.py#L1730-L1736)

![pool_configurator.py 红框标出第 1731 至 1735 行，按注意力数据并行组数分配运行上限](plates/code-14-pool_configurator-1730.png)

<details>
<summary>展开源码 · 按注意力数据并行组数分配运行上限</summary>

```python
self.attn_dp_size = kvc.attn_dp_size
self.requested_max_running_requests_per_worker = (
    max(1, get_schedule().max_running_requests // kvc.attn_dp_size)
    if get_schedule().max_running_requests is not None
    else None
)
self.disaggregation_mode = get_disagg().disaggregation_mode
```

</details>

在客户端眼里，一条请求只要发出去还没收完，就算**在途**。在调度器眼里，有些请求已进入本轮计算，有些还在等待。于是某组可以同时有三条在途请求，其中两条运行，一条排队。

### 逐条轮转

假设现在八条请求正好每组两条。组 2 刚完成一条，原来的客户端马上补上第九条。假设轮转指针此时指向组 0，服务就把它送到组 0。

![四组在途数示意，刚完成一条后，轮转发给组0与原组客户端补位的区别](plates/tail-refill.png)

图中第二、三行都是从第一行出发的两种选择。第二行的组 0 有三条，组 2 只有一条。四个组加起来仍是八条。轮转能把一段时间内**新发出的条数**分得很匀，却没有跟踪**各组还剩几条没完成**。这张图用来说明一种可能发生的排队过程，真实实验没有记录到这一次分配。

本次服务把读取输入和逐步生成放在一起，没有指定额外的负载均衡参数。按[默认参数](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/arg_groups/fields/parallel.py#L96-L108)和下面的配置解析逻辑，自动策略会选 `round_robin`，也就是轮转。

[SGLang · serving_hook.py 第 314–328 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/arg_groups/serving_hook.py#L314-L328)

![serving_hook.py 红框标出第 322 至 326 行，自动策略在当前部署下选轮转](plates/code-14-serving_hook-314.png)

<details>
<summary>展开源码 · 自动策略在当前部署下选轮转</summary>

```python
if cfg.load_balance_method == "auto":
    # Default behavior:
    # - non-PD: round_robin
    # - PD prefill: follow_bootstrap_room
    # - PD decode: round_robin
    declare_resolution(
        server_args,
        "_handle_load_balance_method",
        load_balance_method=(
            "follow_bootstrap_room"
            if cfg.disaggregation_mode == "prefill"
            else "round_robin"
        ),
    )
    return
```

</details>

红框里的 `prefill` 特指把预填充单独部署的节点。普通图文请求也要做预填充，但这次没有把该阶段拆到另一套服务上，因此走第 325 行。

[SGLang · data_parallel_controller.py 第 950–963 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L950-L963)

![data_parallel_controller.py 红框标出第 960 至 963 行，选定可用组并移动轮转指针](plates/code-14-data_parallel_controller-950.png)

<details>
<summary>展开源码 · 选定可用组并移动轮转指针</summary>

```python
def round_robin_scheduler(self, req: Req):
    if self.maybe_external_dp_rank_routing(req):
        return

    active = self._routable_workers()
    if not active:
        raise DPRoutingUnavailable(
            "No active DP workers are available for routing."
        )

    slot = active[self.round_robin_counter % len(active)]
    self.round_robin_counter = (self.round_robin_counter + 1) % len(active)
    logger.debug(f"Choose worker {slot}")
    sock_send(self.workers[slot], req)
```

</details>

第 951 行先处理客户端点名的组。没有指定时，第 954 行取得可接收请求的组。红框第 960 行用计数器选下一组，再把计数器往前挪一格。这里没有比较各组正在生成的回答还有多长。

### 让客户端在原组补位

实验里的八个客户端从 0 编到 7。把客户端 0 和 4 固定发给组 0，1 和 5 发给组 1，依此类推。任一客户端都等上一条结束才发下一条。所以每组同时最多有这两个客户端各自的一条请求。

[测试客户端 · mixed.py 第 40–56 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/mixed.py#L40-L56)

![mixed.py 红框标出第 48 至 50 行，按客户端编号指定组号](plates/code-14-mixed-40.png)

<details>
<summary>展开源码 · 按客户端编号指定组号</summary>

```python
def client(worker):
    rows = []
    barrier.wait(timeout=30)
    while True:
        try:
            position, req, body, info = tasks.get_nowait()
        except Empty:
            return rows
        rank = worker % 4 if mode.endswith("fixed") else None
        if rank is not None:
            body["routed_dp_rank"] = rank
        send = Request(req.full_url, json.dumps(body).encode(), req.headers)
        row = execute(
            (send, dict(info, rank=rank, client=worker, position=position)), None
        )
        rows.append(row)
        assert row["ok"] and row["cached"] == 0, row
```

</details>

第 48 行用的是 `worker % 4`。这里 `worker` 是客户端编号。若改成第 45 行取到的任务序号 `position % 4`，同一个客户端每次可能去不同组，刚才的上限就失效了。第 50 行把组号放进请求体的 `routed_dp_rank`，第 52 行同步等待请求结束。

这个方法限制了同时在途数，没有规定每组最终必须完成相同条数。第一轮原序绑定的 84 条记录中，指向四个组的请求分别有 **21、23、19、21** 条。先处理完的客户端会更早从公共队列拿走下一条。

<details>
<summary>服务收到 routed_dp_rank 后的处理</summary>

[SGLang · data_parallel_controller.py 第 934–948 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L934-L948)

![data_parallel_controller.py 红框标出第 945 至 947 行，将请求交给指定的工作进程](plates/code-14-data_parallel_controller-934.png)

<details>
<summary>展开源码 · 将请求交给指定的工作进程</summary>

```python
def maybe_external_dp_rank_routing(self, req: Req):
    if req.routed_dp_rank is not None:
        rank = req.routed_dp_rank
        if (
            rank < 0
            or rank >= len(self.workers)
            or rank not in self._active_workers
            or rank in self._draining_slots
            or self.workers[rank] is None
        ):
            raise DPRoutingUnavailable(f"DP rank {rank} is not active.")
        logger.debug(f"Direct routing to DP rank {rank}")
        sock_send(self.workers[rank], req)
        return True
    return False
```

</details>

第 937–944 行检查目标组是否有效、是否还接收新请求。红框第 946 行把请求发给指定进程，然后返回 `True`，外层轮转函数随即结束。目标组不可用时，这个版本会报路由不可用。生产环境若允许实例增减或下线，固定取余还需要处理成员变化。

实验文件中的 `rank` 是客户端要求的目标，自动分发时为 `null`。实际执行组号还需服务端按请求编号记录，不能用文件行号取余来补。

[服务进程数的计算](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/runtime_context.py#L217-L222) · [分发策略的注册](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L194-L204) · [每组预填充预算](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/arg_groups/parallel_hook.py#L512-L521)

</details>

## 4. 同一批图文请求重放四次

从长测里发现第 4 位经常慢，最直接的对照是打乱顺序。另一种办法是保持顺序，单独改变分发方式。把这两个条件交叉，就能看到打乱顺序之后，固定客户端还有多少作用。

这次另起同配置的服务，先预热 48 条。每轮准备 84 条请求，把 42 条的输入和输出组合走两遍。每一轮的同一份任务清单分别跑四次。

| 日志名称 | 入队顺序 | 选组方法 |
| --- | --- | --- |
| `cycle-auto` | 原来的循环 | 服务自动轮转 |
| `cycle-fixed` | 原来的循环 | 客户端固定组 |
| `shuffle-auto` | 打乱 | 服务自动轮转 |
| `shuffle-fixed` | 打乱 | 客户端固定组 |

两轮一共 `84 × 4 × 2 = 672` 条正式请求，另有 48 条预热。正式请求全部完成，实际输出长度都等于目标值，报告的前缀命中均为零。

![混合回放原始终端，列出预热和两轮正式测试各窗口的中位数、P95、超过五秒条数和吞吐](plates/tail-terminal.png)

读这张[原始终端截图](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/host-mixed.png)，先跳过 `R=0` 的预热。`N` 是这一次发了几条，`TTFT50` 和 `TTFT95` 的单位是毫秒，`>5s` 是等待超过五秒的条数。最后一列是整段时间内每秒生成多少个 token。

找两行 `shuffle-auto`。两次都是 84 条中有 13 条超过五秒。再找两行 `shuffle-fixed`，两次都是零。打乱顺序后，慢请求仍然存在，但有些慢请求换了编号。

<details>
<summary>控制输入和顺序，以及两轮测试的执行先后</summary>

[测试客户端 · mixed.py 第 28–38 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/mixed.py#L28-L38)

![mixed.py 红框标出第 29 至 31 行，同一轮用相同的随机顺序](plates/code-14-mixed-28.png)

<details>
<summary>展开源码 · 同一轮用相同的随机顺序</summary>

```python
barrier = Barrier(CLIENTS + 1)
order = list(range(len(work)))
if mode.startswith("shuffle"):
    random.Random(1214 + trial).shuffle(order)
for position, idx in enumerate(order):
    req, info = work[idx]
    body = json.loads(req.data)
    body["cache_salt"] = hashlib.sha256(
        f"replay-{trial}-{mode}-{idx}".encode()
    ).hexdigest()
    tasks.put((position, req, body, info))
```

</details>

第 31 行的随机种子只取决于轮次。同一轮里，两种打乱模式拿到相同的任务排列。第 35–37 行给每次回放不同的缓存盐，隔开缓存复用。因此要核对[图文消息的摘要](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/load.py#L60-L77)、实际输入长度和输出长度。若把整个请求体拿去逐字节比较，缓存盐与路由字段本身就不同。

[测试客户端 · mixed.py 第 87–100 行](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/mixed.py#L87-L100)

![mixed.py 红框标出第 99 至 100 行，第二轮交换四种条件的执行顺序](plates/code-14-mixed-87.png)

<details>
<summary>展开源码 · 第二轮交换四种条件的执行顺序</summary>

```python
window(0, "burn-fixed", warm, out)
for trial in (1, 2):
    work = [
        request(
            "sg",
            *TYPES[i % len(TYPES)],
            LENGTHS[i % len(LENGTHS)],
            14000 + trial * COUNT + i,
            None,
        )
        for i in range(COUNT)
    ]
    for mode in MODES if trial == 1 else reversed(MODES):
        window(trial, mode, work, out)
```

</details>

第一轮按脚本中[列出的四个模式](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/mixed.py#L19-L23)依次执行，第二轮反过来。这样两种分发方法都有先跑和后跑的机会。八个客户端何时空出来取下一条，仍取决于前一条的完成时间。相同的队列顺序没有固定每条请求的实际到达时刻。

四卡环境为 CANN 9.3.0.P250 B221、SGLang [6266398](https://github.com/sgl-project/sglang/commit/6266398bd1913f3165db3c004b47924e9cb2fcfd) 加 [Engram 主存布局实验补丁](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/packed.patch)。注意力 DP4、每组注意力 TP1，专家并行 EP4。解码图开启，投机解码与思考关闭。温度为 0，忽略提前结束标记以固定输出长度。图文内容和运行环境的详细说明见[四卡实验记录](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8119710125)。

</details>

### 打乱顺序后，另一条请求等了十二秒

看开头那条文档请求，再对照第 14155 号请求。后者带三张高清截图，输入 2,553 个 token，输出 512 个。下面四列都只看等到第一段正文的时间，单位为秒。

| 编号 | 原序自动 | 原序绑定 | 打乱自动 | 打乱绑定 |
| --- | ---: | ---: | ---: | ---: |
| 14129 | **7.741** | 0.187 | 0.349 | 0.595 |
| 14155 | 0.686 | 0.570 | **12.534** | 0.585 |

第 14129 号从队列下标 45 移到 1，自动分发时快了很多。第 14155 号从 71 移到 73，只差两个位置，却从不到一秒变成十二秒多。队列里的下标是定位日志的线索，拿它来预测下一批请求的耗时就不可靠了。

把每种条件下的两轮记录合在一起，各有 168 条。下图把每组的等待时间从短到长排开，右侧向上抬起的那一段，对应等待最久的一批请求。

![原序和打乱各自的168条记录按首段延迟排序，自动分发分别有18和26条超过5秒](plates/tail-sorted.png)

| 顺序与分发 | TTFT 中位数 | TTFT P95 | 超过 5 秒 |
| --- | ---: | ---: | ---: |
| 原序自动 | 564 ms | **7,159 ms** | 18 / 168 |
| 原序绑定 | 327 ms | **790 ms** | 0 / 168 |
| 打乱自动 | 587 ms | **9,114 ms** | 26 / 168 |
| 打乱绑定 | 340 ms | **820 ms** | 0 / 168 |

自动分发时，原序的 18 条慢请求全是短回答。打乱后 26 条慢请求里，11 条输出 128，11 条输出 512，4 条输出 1,024。如果只给短回答单开一条队列，这批长回答的等待仍需要解释。

<details>
<summary>从两次各 84 条的结果重算 P95</summary>

原序自动的两轮 P95 分别为 7,166.0 和 7,121.8 毫秒。把它们平均得到 7,143.9 毫秒，和上表不同。

这里把 [168 条原始记录](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/mixed.jsonl)一起排序，使用与[客户端](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/mixed.py#L70-L78)一致的线性插值。位置从 1 开始算，第 `1 + (168 − 1) × 0.95 = 159.65` 位落在第 159 和 160 条之间。两条分别为 7,122.939 和 7,178.674 毫秒，结果约为 `7,122.939 + 0.65 × (7,178.674 − 7,122.939) ≈ 7,159.17` 毫秒。

</details>

## 5. 45 条请求更早看到开头，却更晚收完

从使用者的角度看，读图聊天希望尽快看到第一句，批量转录则要等最后一个字写完才能交给下一步。两类任务会从同一张测试表里得出不同的选择。

下面只比较原序的 168 对记录。每对请求的轮次、编号、图文消息摘要和输出长度都相同。逐条比较耗时，分别数出绑定后首段和全文更快的条数。

| 输出长度 | 配对数 | 更早看见正文 | 更早收完 |
| --- | ---: | ---: | ---: |
| 128 | 72 | 63 | **60** |
| 512 | 72 | 36 | **14** |
| 1,024 | 24 | 16 | **6** |
| 合计 | 168 | 115 | 80 |

115 和 80 这两列里，有些编号同时出现，有些只在一列出现。把同一个编号的两个结果放到一起数，才能看出谁等得更久了。

| 绑定后的变化 | 全文更早收完 | 全文更晚收完 |
| --- | ---: | ---: |
| 首段更早 | 70 | **45** |
| 首段更晚 | 10 | 43 |

例如第 14093 号，两次都生成 1,024 个 token。绑定后，首段从 475.97 ms 提前到 194.21 ms，省了 281.76 ms。可整条耗时从 20,594.69 ms 增到 21,125.55 ms，多了 530.86 ms。把首段扣掉，后半程多用了约 813 ms，足以抵消开头省下的时间。

在这 45 条里，输出 128、512、1,024 个 token 的分别有 8、25、12 条。交互界面可以提前显示开头，等完整结果再入库的程序却要多等一会儿。

128 个 token 的短回答，整条请求的中位耗时从 5.41 秒降到 2.77 秒。1,024 个 token 的长回答则从 20.62 秒增到 21.53 秒。短答省下来的等待时间很可观，长答还要持续生成很久，后半段的速度就很重要。

<details>
<summary>另一条长回答的分段计时，开头和后续生成都变慢</summary>

拿第 14086 号单张文档请求算一次。两次都生成了 1,024 个 token。

| 时间 | 自动分发 | 客户端绑定 |
| --- | ---: | ---: |
| 首段等待 | 326.19 ms | 782.78 ms |
| 后续每个 token 平均间隔 | 19.31 ms | 20.44 ms |
| 整条耗时 | 20.09 秒 | 21.69 秒 |

用原始精度算，后续平均间隔每次多约 1.12 毫秒，乘以 1,023 个间隔，累计多了约 1.15 秒。再加首段多等的 0.46 秒，就能解释这条请求多花的大约 1.60 秒。这个拆法能指出时间花在哪一段，具体是哪一步计算变慢，还要看服务端。

</details>

### 全部请求的收尾时间

每轮原序回放，84 条合计生成 35,328 个 token。第一轮自动分发花了 108.88 秒，固定客户端花了 98.80 秒。八个客户端在同时工作，完成较早的客户端会继续取任务，整批耗时不能把每条耗时直接相加。

| 两轮合计，含收尾 | 总耗时 | 输出吞吐 | 整条耗时中位数 |
| --- | ---: | ---: | ---: |
| 原序自动 | 217.90 秒 | 324.25 token/s | 10.08 秒 |
| 原序绑定 | 197.23 秒 | 358.24 token/s | 10.51 秒 |
| 打乱自动 | 223.13 秒 | 316.66 token/s | 9.92 秒 |
| 打乱绑定 | 187.90 秒 | 376.02 token/s | 9.83 秒 |

每行的总输出都是 70,656 个 token。按[计时窗口](https://github.com/AkiYangDev/sglang/blob/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/mixed.py#L58-L65)算，绑定后原序吞吐提高 10.5%，打乱后提高 18.7%。原序下，整批任务提前约 21 秒做完，单条请求的中位耗时却增加了约 0.44 秒。做批处理验收时，既要看整批交付时间，也要看长任务能否在各自的截止时间前完成。

## 6. 在服务端区分排队和计算

两轮正式回放里，自动分发有 **44 / 336** 条请求等了超过 5 秒，客户端绑定为 **0 / 336**。固定客户端改变了请求的去向，也改变了它们完成和补位的时刻。现有数据没有逐条记录实际执行组和排队时间，无法把第 14129 号请求省下的 7.55 秒全算给排队。绑定条件也没有重跑一小时。

要继续定位，优先补两份记录。一份按组看当时有多少工作，另一份按请求看它等在哪一步。

### 先看各组的队列

这版 SGLang 提供 [`/v1/loads` 接口](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/entrypoints/v1_loads.py#L111-L138)。在能访问测试服务的终端中，把 `BASE_URL` 设到服务根地址，不带末尾的 `/v1`。下面的 Bash 命令适用于装有 curl 和 jq 的环境，启用了鉴权时按本地方式带上认证信息。

```bash
curl -fsS "$BASE_URL/v1/loads?include=core" |
  jq -r '.loads[] | [.timestamp, .dp_rank, .num_running_reqs,
      .num_waiting_reqs, .num_waiting_uncached_tokens,
      .num_total_tokens, .max_running_requests] | @tsv'
```

在本文配置下，预期能按组号看到 0 到 3 四行。左起依次是快照时间、组号、运行条数、等待条数、等待预填充的未缓存 token 估计值、总 token 负载和运行上限。[字段生成位置](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/scheduler_components/load_inquirer.py#L327-L344)给出了每一列的来源。这段命令供下一次复测使用，前面的历史曲线没有采集这些列。

保存连续快照时要保留时间戳。同一个时间戳被读了五次，仍然只有一份观测。把慢请求的起止时间标在旁边，重点找三类现象。

| 持续看到的现象 | 下一步核对 |
| --- | --- |
| 一组满载且排队，其他组有空位 | 对照实际路由和各组请求结束时刻，检查下一条发给了谁 |
| 各组都排队，等待条数还在增长 | 固定图片和输出比例，降低到达速率，观察积压能否消退 |
| 等待条数相近，一组待处理的输入明显更长 | 按图片网格、输入长度和缓存命中分组，检查大图和长提示词是否集中 |

还有一种情况，快照里没有排队，客户端却已经等了很久。前端可能仍在处理图片，也可能有请求发出后尚未被调度器的快照计入。这里有个容易漏掉的统计条件。

[SGLang · load_snapshot.py 第 369–377 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/load_snapshot.py#L369-L377)

![load_snapshot.py 红框标出第 373 至 376 行，多组时未点名的请求不能归到某一组](plates/code-14-load_snapshot-369.png)

<details>
<summary>展开源码 · 多组时未点名的请求不能归到某一组</summary>

```python
def _counted_rank(dp_rank: Optional[int], num_dp_ranks: int) -> Optional[int]:
    """The rank a request naming ``dp_rank`` counts toward: the only one if it
    names none, or None if it names none of several or a rank past the
    launch-time ones, which has no snapshot slot either."""
    if dp_rank is None and num_dp_ranks == 1:
        return 0
    if dp_rank is None or not 0 <= dp_rank < num_dp_ranks:
        return None
    return dp_rank
```

</details>

[`num_unreceived_reqs`](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/load_snapshot.py#L462-L486)试图统计前端已接收、调度器尚未计入的请求。红框里的 `_counted_rank` 只有在单组时才能把未指定目标的请求归到组 0。多组自动分发时，前端还不知道控制器稍后会选谁，函数返回 `None`，[这条记录会被跳过](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/load_snapshot.py#L421-L429)。所以这个字段为零时，仍需查从前端到调度器的时间。直接拿它比较自动和绑定两组，统计范围也会有差别。

### 再查一条慢请求的时间点

建议让客户端请求编号和服务端请求 ID 可以相互查到。用同一个编号串起图片完成处理、[分发开始](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L416-L429)、实际组号、[进入等待队列](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/scheduler.py#L5104-L5114)、[首次被选入计算批次](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/scheduler.py#L6414-L6422)、[预填充结束](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/observability/req_time_stats.py#L936-L951)和客户端收到正文的时间。

[SGLang · req_time_stats.py 第 884–896 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/observability/req_time_stats.py#L884-L896)

![req_time_stats.py 红框标出第 890 至 894 行，记录首次计算前的排队时间](plates/code-14-req_time_stats-884.png)

<details>
<summary>展开源码 · 记录首次计算前的排队时间</summary>

```python
def set_forward_entry_time(self, ts=None):
    ts = ts or time.perf_counter()
    if self.forward_entry_time == 0.0:
        self.forward_entry_time = ts
        self.last_forward_entry_time = ts
        self.queue_duration_s += ts - self.wait_queue_entry_time

        if self.enable_metrics:
            # One sample per request: the wait before the first forward.
            self.metrics_collector.observe_queue_time(
                ts - self.wait_queue_entry_time
            )
```

</details>

第 886 行检查这是不是首次进入前向计算。打开指标采集时，红框用此刻减去进入等待队列的时间，记录首次计算前的排队时长。多次分块处理同一条输入，后续各轮不会都作为第一次排队记入这个指标。

[`sglang:queue_time_seconds`](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/observability/metrics_collector.py#L809-L815) 是汇总许多请求的直方图，适合看一段时间的排队分布。要定位某一条，仍需带请求 ID 的日志或 trace。可以按下面的顺序读。

1. 首次计算前就等了很久，同时目标组满载，先查分发与补位。
2. 入队很快、首次被选中也快，但预填充结束很晚，再打开 [MindStudio 时间线](https://github.com/AkiYangDev/sglang/issues/60)，看图片编码、分块间隔和已有生成批次的影响。
3. 服务端已经产出正文，客户端仍然很晚才收到，查返回端的流式输出、代理缓冲和网络。

客户端和服务端的单调时钟可能有不同起点。先在各自进程内求时间差，再用请求 ID 对照。不要把客户端的 `perf_counter()` 和另一台机器的读数直接相减。

## 7. 按请求数和 token 负载分组

实验的关键约束是每个客户端只保留一条在途请求。线上一个连接可以并发提交许多请求，活跃用户也会变化。把用户编号或连接编号对 4 取余，无法保证每组只有两条在途。遇到一个持续上传大图的用户，还可能把负载长期压在同一组。

这种情况下，值得对照 SGLang 自带的两种策略。下面读的是这次实验对应的源码，**这两种策略没有参加上述测速**。

| 启动参数 | 选择依据 | 容易忽略的差异 |
| --- | --- | --- |
| `--load-balance-method total_requests` | 运行和等待的请求总数 | 同为两条，可能是两张小图，也可能是两条多图长回答 |
| `--load-balance-method total_tokens` | 当前 token 负载，平手时再看请求数 | 已知输入长度与剩余生成时长、视觉计算成本各不相同 |

[SGLang · data_parallel_controller.py 第 140–155 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L140-L155)

![data_parallel_controller.py 红框标出第 141 至 148 行，选择请求最少或 token 最少的组](plates/code-14-data_parallel_controller-140.png)

<details>
<summary>展开源码 · 选择请求最少或 token 最少的组</summary>

```python
def dispatch(self, method: LoadBalanceMethod, estimated_tokens: int = 0):
    if method == LoadBalanceMethod.TOTAL_REQUESTS:
        target_rank = self.total_requests.index(min(self.total_requests))
    elif method == LoadBalanceMethod.TOTAL_TOKENS:
        # Use total_requests as a tie-breaker when total_tokens are equal
        target_rank = min(
            range(self.num_dp_ranks),
            key=lambda i: (self.total_tokens[i], self.total_requests[i]),
        )
    else:
        return None

    # Increment the load of that worker by one as a heuristic
    self.total_requests[target_rank] += 1
    self.total_tokens[target_rank] += estimated_tokens
    return target_rank
```

</details>

红框里第 142 行取请求数最少的组，第 147 行先比较 token 总数，再比较请求数。看一个简化例子。组 0 只有一条任务，累计占用 2,500 个 token。组 1 有两条，各 300 个。若只在这两组中选，按请求数会挑组 0，按 token 数会挑组 1。哪一组先空出来，还取决于旧请求要继续写多久。

<details>
<summary>沿源码核对一次负载更新和新请求分配</summary>

[SGLang · data_parallel_controller.py 第 129–139 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L129-L139)

![data_parallel_controller.py 红框标出第 135 至 138 行，按运行数和等待数更新请求负载](plates/code-14-data_parallel_controller-129.png)

<details>
<summary>展开源码 · 按运行数和等待数更新请求负载</summary>

```python
def update_budget(self, loads):
    """Update budget from shm snapshots, skipping stale reads."""
    for load in loads:
        if load.timestamp == self.last_timestamp[load.dp_rank]:
            continue
        self.last_timestamp[load.dp_rank] = load.timestamp
        self.total_requests[load.dp_rank] = (
            load.num_running_reqs + load.num_waiting_reqs
        )
        self.total_tokens[load.dp_rank] = load.num_total_tokens
```

</details>

调度器定期提供各组的快照。第 132 行跳过旧时间戳，第 135–137 行把运行数和等待数相加。下面的 `num_total_tokens` 来自另一处统计。

[SGLang · load_inquirer.py 第 180–193 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/scheduler_components/load_inquirer.py#L180-L193)

![load_inquirer.py 红框标出第 184 至 186 行，已占用的位置加上仍在队列中的序列长度](plates/code-14-load_inquirer-180.png)

<details>
<summary>展开源码 · 已占用的位置加上仍在队列中的序列长度</summary>

```python
num_waiting_reqs = sum(len(queue) for queue in waiting_queues)
num_used_tokens, kv_token_usage = (
    self.pool_stats_observer.get_pool_stats().get_kv_token_stats()
)
num_total_tokens = num_used_tokens + sum(
    req.seqlen for queue in pending_token_queues for req in queue
)
# A chunked request is in no queue, so count the part of its prompt not yet
# in num_used_tokens; prefix_len lags the chunk just run until the next pass.
chunked_req = self.get_chunked_req()
if chunked_req is not None:
    held = max(chunked_req.prefix_len, chunked_req.kv.kv_allocated_len)
    num_total_tokens += max(0, chunked_req.seqlen - held)
num_active_tokens = max(0, num_total_tokens - awaiting_kv_tokens)
```

</details>

第 181–183 行读取已使用的 KV 位置，即模型为前文保留的注意力数据。红框又加上待处理队列中请求的序列长度。正在分块的请求可能不在队列中，第 189–192 行还会补上它尚未占用的位置。这里用的总量包括已有历史，而等待处理的未缓存输入只反映其中一部分工作。

[SGLang · data_parallel_controller.py 第 983–993 行](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L983-L993)

![data_parallel_controller.py 红框标出第 987 至 992 行，按新请求已知的输入长度增加负载](plates/code-14-data_parallel_controller-983.png)

<details>
<summary>展开源码 · 按新请求已知的输入长度增加负载</summary>

```python
def total_tokens_scheduler(self, req: Req):
    if self.maybe_external_dp_rank_routing(req):
        return
    # input_embeds requests carry input_ids=None.
    estimated_tokens = (
        len(req.input_ids) if req.input_ids is not None else len(req.input_embeds)
    )
    target_worker = self.dp_budget.dispatch(
        LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=estimated_tokens
    )
    sock_send(self.workers[self._redirect_if_draining(target_worker)], req)
```

</details>

新请求到达时，第 988 行取输入 ID 的长度，直接给输入向量时则取向量行数。选好组后，控制器[先把该组的计数加上去](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L152-L155)。若短时间到了一批请求，后续选择就可以看见刚派出去的工作。该版本还[限制读取快照的频率](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L392-L407)，两次刷新至少间隔 20 毫秒，避免立刻用旧值覆盖增量。

两种策略都[先检查外部指定的组号](https://github.com/sgl-project/sglang/blob/6266398bd1913f3165db3c004b47924e9cb2fcfd/python/sglang/srt/managers/data_parallel_controller.py#L977-L992)。测试时去掉请求里的 `routed_dp_rank`，再分别启动不同策略的服务。否则改了启动参数，客户端仍在替控制器选组。

</details>

### 对照实验的验收条件

保留轮转作为基线。每次只换一种分发方法，保持权重、卡数、运行上限、预填充分块、图像与前缀缓存、投机开关一致。先重放同一批图文消息，核对实际输入和生成长度，再按业务的到达时间重放一轮。

- **读图聊天**按单图、三图和输出长度分组，记录 TTFT 的中位数、P95、超过业务时限的条数和失败数。高分位旁边保留样本数，只有几十条时还应直接查看最慢的几条。
- **长文档转录**另看每条完成时间、后续生成间隔和整批收尾。上面原序回放的 24 条长回答中，固定客户端后只有 6 条更早收完。
- **突发流量**记录实际到达速率和各组等待数。闭环测试里某条请求变慢，客户端自然会晚发下一条。真实到达速率保持不变时，等待队列可能继续增长。突发结束后，还要量队列恢复到原有水平需要多久。

在这组四卡八路实验里，固定客户端压低了首段等待的长尾，代价是部分长回答更晚完成。下一次遇到第 14129 号这样的请求，先把它的目标组、首次排队时长和其他组同时刻的空位放在一起，再决定要调整分发策略，还是继续查视觉计算。

## 8. 用原始记录复算

要核对第 5 节的交叉表，在下方准备好文件后运行 `python3 analyze.py --joint cycle`。最后一行按“两个时间都提前、只有首段提前、只有全文提前、两个都没提前”的顺序输出 `70 45 10 43`。这批数据没有时间恰好相等的配对。单条记录用 `python3 analyze.py --serial 14093`。

下载 [analyze.py](balance/analyze.py) 和 [原始记录 observations.zip](balance/observations.zip)，放在同一目录。也可以下载文末系列压缩包，进入 `balance` 目录。保留里面的 `observations.zip`，脚本会直接读取。只需要 Python 3.10 及以上版本，无需模型和加速卡。

```bash
python3 analyze.py
python3 analyze.py --serial 14129
python3 analyze.py --serial 14155
python3 analyze.py --order cycle
python3 analyze.py --order shuffle
```

第一条命令校验正式请求是否完成、输出长度、缓存、同一轮的图文消息摘要与任务次序，并打印长测和回放的结果。可以用 `over_5s` 列核对第四个位置的 369 条，以及两种顺序下的 18 条和 26 条。

```text
steady: 2890 over 5s: 386
slot  output  count  over_5s
   1     128    413       16
   2     512    413        0
   3    1024    413        1
   4     128    413      369
   5     512    413        0
   6     128    413        0
   7     512    412        0
mode              n   p95_ms  over_5s   tok/s
cycle-auto      168  7159.17       18  324.25
cycle-fixed     168   789.54        0  358.24
shuffle-auto    168  9113.81       26  316.66
shuffle-fixed   168   820.15        0  376.02
```

<details>
<summary>按编号查到文章开头的两条请求</summary>

`pos` 为从 0 开始的队列下标。`first_ms` 是看到首段正文的时间，`end_ms` 是收完的时间，两者都从各自请求发出时算起。

```text
mode           pos  prompt  output  first_ms   end_ms
cycle-auto      45     573     128   7740.52  9930.12
cycle-fixed     45     573     128    187.46  2491.03
shuffle-auto     1     573     128    349.42  3075.44
shuffle-fixed    1     573     128    595.07  3301.82

mode           pos  prompt  output  first_ms   end_ms
cycle-auto      71    2553     512    685.95 10472.90
cycle-fixed     71    2553     512    570.30 11119.50
shuffle-auto    73    2553     512  12534.00 21388.23
shuffle-fixed   73    2553     512    584.73 10504.05
```

</details>

<details>
<summary>逐对统计有多少条更早开始、更早收完</summary>

下面先列原序，再列打乱顺序。`earlier_first` 和 `earlier_end` 分别统计客户端绑定后有多少条 TTFT 和 E2E 更短。最后两列是对应输出长度的整条耗时中位数，单位为毫秒。

```text
output   n  earlier_first  earlier_end  auto_end_ms  fixed_end_ms
   128  72             63           60      5409.13       2774.28
   512  72             36           14     10405.00      10833.81
  1024  24             16            6     20621.86      21533.52
   all 168            115           80     10077.94      10514.61

output   n  earlier_first  earlier_end  auto_end_ms  fixed_end_ms
   128  72             51           47      3088.47       2904.96
   512  72             47           36     10566.35      10361.55
  1024  24             15           10     20453.02      20983.68
   all 168            113           93      9916.81       9831.97
```

</details>

[长测原始文件](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/steady.jsonl) · [四组回放原始文件](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/mixed.jsonl) · [终端原文](https://raw.githubusercontent.com/AkiYangDev/sglang/cd3ee566cd6c405ceadde9bf0263b50cb6e79f20/round2/gresults/mixed.log) · [多模态请求的调度与首 Token 延迟优化](https://github.com/AkiYangDev/sglang/issues/59)
