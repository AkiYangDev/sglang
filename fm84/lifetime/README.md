# 4 × 84 GiB 模拟测试 · 减少 Engram 计算时的显存峰值

**44 路三图两轮共 88 条全部完成，映射告警从 43 条降到 0，最低采样余量从 66 增至 185 MiB。** 这组证据支持继续验证候选。短测未覆盖长稳，跨并发档的一个短输出仍有差异。

## 同为 44 路，改动前后有什么差别

| 配置 | 图数 | 请求数 | 输出 token/s | TTFT 中位 / 最大 (s) | TPOT 中位 (ms) | E2E 中位 (s) | 最低余量 (MiB) | 映射告警 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [原配置](../rise/gg44/gg44.sh) | 1 | 132 | 1145.38 | 8.83 / 17.21 | 29.79 | 39.14 | 50 | 0 |
| [提前释放](life44/life44.sh) | 1 | 132 | 1161.42 | 8.71 / 16.96 | 29.44 | 38.65 | 207 | 0 |
| 原配置 | 3 | 88 | 1115.39 | 10.06 / 19.62 | 29.42 | 40.38 | 66 | 43 |
| 提前释放 | 3 | 88 | 1160.33 | 8.94 / 17.10 | 29.19 | 38.81 | 185 | 0 |

两次启动脚本逐字节一致，比较的是不同轮次。单图吞吐增加 1.40%，三图增加 4.03%。三图首轮从 1073.94 到 1145.00，第二轮从 1160.17 到 1176.06。原配置告警集中在首轮，不能把两轮合并的增幅直接当作稳定解码收益。

**冷启动复核**　[40 路](cold40/cold40.sh) 未加这两项提前释放改动。单图 120 条为 1118.30 输出 token/s，三图 80 条为 1108.62，最低采样余量 165 / 144 MiB，零映射告警。[上轮 40 路](../rise/gg40/gg40.sh) 分别为 1115.29 和 1122.38。两次均完整跑完。40 路可作为复现起点。

## 显存为什么能省下来

1. [残差引用](residual.patch)　mHC 的状态对象接管张量后，局部变量仍指向同一块存储。第一个 Engram 的输出会留到下一次赋值。在状态接管后释放这个局部引用。
2. [查表结果](rows.patch)　先计算投影，再释放未投影的行。Gate 只使用投影输出。两处均未改动数学运算顺序和 dtype，未单独测各项吞吐。

额外使用单图、并发 1、输入 4096、输出 4 采集内存。用 OP_MEMORY 中最高的 allocationTotalAllocated 减去首次分配前的已分配量，四个 rank 均从 **920.18 降至 816.17 MiB**。基线为 40 路服务，候选为 44 路，静态池大小不同，因此这里只比较相同请求的增量。该值和上表的设备空闲量口径不同。

[基线峰值时仍在用的张量](cold40/profile/live0.csv) 包括 80 MiB 的 aten::where 输出和 24 MiB 的未投影行。前者存活约 93.4 ms。[候选峰值](life44/profile/live0.csv) 不再出现这两项，差额与约 104 MiB 的测量结果吻合。

| 服务 | 4 个 rank 的 MindStudio 数据库 | 增量明细 | 32 token 短输出摘要 |
|---|---|---|---|
| cold40 | [下载 ZIP](cold40/profile/cold40.zip) | [CSV](cold40/profile/allocated.csv) | [SHA-256](cold40/parity.txt) |
| life44 | [下载 ZIP](life44/profile/life44.zip) | [CSV](life44/profile/allocated.csv) | [SHA-256](life44/parity.txt) |

解压后在 MindStudio Insight 中打开对应的 `card-*_ascend_pt` 目录。数据库移除主机标识和环境元数据，核对过任务、算子和内存表。用 [memory.py](memory.py) 可从解压目录重新生成峰值表。

**正确性边界**　正式请求均检查输入输出长度、缓存和结束原因。四个额外短请求中，两个三图和一个单图的输出文本摘要相同，单图样本 37 不同。并发档位和请求历史有差别，无法判断差异由哪项变化导致。本次没有验证逐 token 等价或语义精度。

## 测试和复现

[Issue #76](https://github.com/AkiYangDev/sglang/issues/76) 的 DeepSeek-V4.1-Flash-1214，四张 Ascend 950DT，CANN 9.3.0.P250 B221。实卡每张 96 GiB，另一个进程在每张卡上持有 12,288 MiB，模拟每卡 84 GiB 容量。TP4、EP4、attention DP1，Engram 表与 scales 卸载到主存。关闭思考和投机解码。每组同时发送全部请求，不限速，temperature 0，ignore_eos，随机 salt 隔离前缀，图像预处理缓存关闭。单张或三张 640×384 PNG，含模板和图片共 4096 输入，固定 1024 输出。服务先跑 4 条同长度预热，再测三轮单图和两轮三图。

基于 [6266398bd1](https://github.com/sgl-project/sglang/commit/6266398bd1913f3165db3c004b47924e9cb2fcfd)，包含 #59860、#62102、#62103，沿用 [实验 TP 补丁](../tp.patch)、[Engram 卸载和 Gate 补丁](../optimization/README.md)、[Argmax 候选](../rise/one_row.py)。每次只启动一套服务。按 #76 第一步准备干净工作目录，包含 `python/sglang`、`ops.tgz`、`measure.py`、`hold.py`、`sample.py`、`wrap.sh` 和 `triton20.py`，设置好 `IMAGE`、`WEIGHTS`、`CPUS`、`MEMS` 和证据仓库根路径 `EVIDENCE`。

```bash
# 从准备好的运行目录启动。每个配置使用单独的工作目录。
D="$EVIDENCE/fm84/lifetime"
TAG=life44
bash "$D/replay.sh" "$TAG"
```

[启动和测试入口](replay.sh) 调用 [容器启动脚本](../launch84.sh) 与 [压测脚本](../concurrency/bench.sh)。分块 2048，普通 HCCL 缓冲 16 MiB，解码图只录对应并发档。40 路 KV 上限 209920，MoE 专用缓冲 176 MiB。44 路为 230912 和 192 MiB。cold40 从空的 torch5、triton5、dsl5 编译目录开始，后续启动复用缓存。若跨运行目录复用，在启动前把上一轮的 `gresults/{torch5,triton5,dsl5}` 复制到新目录的 `results/`。历史 gg44 在单图和三图之间有几秒间隔，本轮连续执行。编译耗时、预热、校验和采集不计入正式吞吐。

```bash
# 根据本目录内的逐请求 JSONL 和四个 rank 的内存采样重新计算
cd "$EVIDENCE/fm84/lifetime"
python3 ../rise/results.py ../rise/gg40 cold40 ../rise/gg44 life44
```

吞吐取各轮输出 token 总数除以各轮墙钟时间之和。TTFT、TPOT 和 E2E 的中位数按同一行全部请求计算。余量取请求起止时间内四个 rank 的最小设备空闲值，在 EXTEND 和每 64 次 forward 采样，可能漏掉瞬时低点。映射告警数取相同时间窗内的日志行数，不代表请求失败数。每轮记录的 decode batch 都检查了并发数和图回放标志。
