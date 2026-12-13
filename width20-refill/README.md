# 补批间隔对照

在 8 张 Ascend 910C 上，沿用[宽度 20 复测环境](https://github.com/AkiYangDev/sglang/tree/8c5efde4e8e38e98e55d427ed90c957e507b07ac/pr1580-5966d77e)。两次服务启动后均先预热每路共享前缀。每轮发压前单独对照 1024 个贪心输出。间隔 1 跑一轮，间隔 2 在同一服务上连续跑两轮。两份启动脚本仅有 PD_INTERVAL 一行差异。保留机器上已有编译缓存。

## 复算已发布数据

```bash
sha256sum -c SHA256SUMS
diff -u start-admit20.sh start-restore20.sh
python3 verify-results.py
python3 timeline.py
```

diff 应显示间隔 1 和 2 的一行差异。timeline.py 从请求明细算出首次有 256 条请求收到首 token、首次完成 256 条、后续完成剩余请求所用的秒数。*-jit.csv 记录对应并发测量期间 SGLang 编译缓存的 .source 和同名 .npubin 文件写入时间，只有表头表示没有新增编译产物。*-prefill.csv 的每行是一个 DP 的一次预填充批次，requests 字段是当次新接入的请求数。

## 复测步骤

在共享同一网络和工作目录的服务端和客户端上准备环境。将此目录放在空的 /a3，权重挂到 /weights。服务端 CANN 9.2.0 B064、torch 与 torch-npu 2.13.0、sgl-kernel-npu 2026.11.0.post4，客户端 Python 3.12、AISBench 3.1.0。

第一次服务端执行

```bash
cd /a3
bash setup-source.sh
bash start-admit20.sh
```

客户端等服务就绪后执行

```bash
cd /a3
python3 prepare.py
python3 warm.py
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir admit20
```

退出上述测试服务，保留输入、源码和编译缓存。第二次在服务端执行

```bash
cd /a3
bash start-restore20.sh
```

客户端等服务就绪后执行

```bash
cd /a3
python3 warm.py
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir restore20
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir again20
```

若新机器首次编译内核，建议保留该次原始结果，在同一服务上用新的输出目录再跑一轮，并分别报告两次全场数据。共享合成前缀的贪心输出重复度很高，不能直接外推至业务流量。
