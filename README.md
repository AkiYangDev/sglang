# 复核纯 D 图回放的 Host 同步

对应 [issue #12](https://github.com/AkiYangDev/sglang/issues/12)。原始数据库含运行环境和路径，公开包提供派生表格与分析脚本。时间线图来自 `fwave-steps.csv`。

![Host 时序](host-timing.svg)

## 正式对照

按 [F 组复测包](https://github.com/AkiYangDev/sglang/tree/47e69986375a0b66512b9fadcaf2c6d6407177c2/pure-D) 准备环境。G 组仅在 F 启动脚本中将 `SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0` 改成 `1`。复测必须使用空闲卡，逐组启动并完成预热。G 测量期间已设置临时管理密钥供后续采集，正式窗口内不启动 profiler。正式请求数 3072，客户端并发 512。

```bash
ais_bench d512.py --mode perf --num-warmups 0 --debug
```

[正式窗口与采集窗口的命令及计数](metrics.json)按 phase 区分。AL 为逐请求平均接受长度的均值，严格接受率为总接受数除以总提议数。吞吐用输出 token 数除以全窗口秒数。

| 窗口 | 用途 | 请求数 | 终端 |
|---|---|---:|---|
| mirror512 | G 正式 | 3072 | [截图](mirror512.png) · [原文](mirror512-terminal.txt) |
| fwave | F 计时 24 步 | 3072 | [截图](fwave.png) · [原文](fwave-terminal.txt) |
| gprobe | G 计时 24 步 | 1536 | [截图](gprobe.png) · [原文](gprobe-terminal.txt) |
| fstack | F 开栈 4 步 | 1024 | [截图](fstack.png) · [原文](fstack-terminal.txt) |
| gstack | G 开栈 4 步 | 1024 | [截图](gstack.png) · [原文](gstack-terminal.txt) |
| profprime448 | F 采集前预热 | 448 | [截图](profprime448.png) · [原文](profprime448-terminal.txt) |
| mirrorprime448 | G 预热 | 448 | [截图](mirrorprime448.png) · [原文](mirrorprime448-terminal.txt) |
| restored448 | 恢复 F 后预热 | 448 | [截图](restored448.png) · [原文](restored448-terminal.txt) |

fwave 为实时截图，其他表格在终端回显各自保存的命令和原始日志尾部后截取。短窗口只缩减请求数，取原样本索引前 N 条。开栈数据仅做函数定位，所有采集和预热轮均不参与正式排名。

## 采集与复算

服务端保持本机监听，启用临时管理密钥。在 AISBench 持续供压时跟踪 DP0 的 Prefill 日志。计时轮跳过前 8 批，参考最近 4 次补入间隔的中位数，提前约 1.47 秒发起采集。开栈轮在负载升高后另采 4 步。各组 `*-settings.json` 记录请求参数，实际还给了独立的 output_dir 与 profile_id。服务将 GPU 活动名映射为 NPU。下面以 F 计时为例，需提前准备环境变量，采集目录为服务容器内路径。

```bash
python3 - <<'PY'
import json, os, urllib.request
with open("fwave-settings.json") as f:
    data = json.load(f)
data.update(output_dir=os.environ["PROFILE_OUTPUT_DIR"], profile_id="fwave")
request = urllib.request.Request(
    "http://127.0.0.1:30000/start_profile",
    data=json.dumps(data).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + os.environ["SGLANG_ADMIN_API_KEY"]})
with urllib.request.urlopen(request, timeout=55) as response:
    print(response.status)
PY
```

下列脚本面向本次实际数据库结构，要求每组目录含 8 个 `*_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler*.db` 文件，以只读方式打开。脚本会在每个组目录中生成派生文件。若采集恢复后数据库已有 TASK 表，需要重新检查设备表，移除当前针对缺表场景的断言再分析。

```bash
python3 timings.py fwave
python3 timings.py gprobe
python3 stats.py fwave gprobe
python3 calls.py fstack gstack
```

- `timings.py` 按库分别关联 STRING_IDS，检查名称映射前后行数及匹配数。只匹配同线程的嵌套时间段。逐步表里的时间戳和时长单位均为 ns，空白表示没有该事件或不可计算。DRAFT 和 VERIFY 的图提交取各自范围内唯一的 aclmdlRIExecuteAsync。
- `stats.py` 输出 ms 汇总。F 取第 2–9、13–23 步，G 取 2–11、15–23 步。每组 152 个 rank 周期为同一台机器上 19 个同步周期的多卡观测，不能当作独立重复实验。before_draft_sync 为进入 DRAFT 前的流同步，DRAFT_pre_sync 为 DRAFT 范围内图提交前在 copy_ 下的同步。DRAFT_memcpy 统计最长同步结束后 100 微秒内第一条 aclrtMemcpy 的 Host 时长。
- `calls.py` 将同步事件关联到同线程外层拷贝和 Python 栈。G 的 other 表示同步落在 DRAFT 和 VERIFY 标记之外，见 `resolve_seq_lens_cpu`。栈只保留最内 7 帧和文件名。
- 设备任务缺失，不能把 Host 等待等同于设备空闲或理论收益。
