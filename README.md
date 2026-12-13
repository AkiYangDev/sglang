# Ascend 910C · DeepSeek V4.1 Flash Decode

从 issue 的环境说明开始，在两只容器共用的 /a3 下操作。服务容器使用 CANN 9.2、匹配的 torch-npu 和 sgl-kernel-npu。客户端预装 AISBench 3.1.0。两边都挂载 /weights，共享本机网络。模型权重、驱动、容器和凭据均未包含。

## 运行

选择一版运行。每次换服务后都要在客户端重新预热。请在专用空目录准备源码，不覆盖运行中的源码目录。

### 最高吞吐 C320，服务端上限 256

服务端运行

```bash
cd /a3
bash setup-source.sh pr
bash start-high.sh
```

服务就绪后在客户端运行

```bash
cd /a3
python3 prepare.py
python3 warm.py
ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir cad320
```

### C320 对照组，服务端上限 256

服务端运行

```bash
cd /a3
bash setup-source.sh pr
bash start-fill.sh
```

服务就绪后在客户端运行

```bash
cd /a3
python3 prepare.py
python3 warm.py
ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir fill320
```

### C256，服务端上限 320

服务端运行

```bash
cd /a3
bash setup-source.sh pr
bash start-pr.sh
```

服务就绪后在客户端运行

```bash
cd /a3
python3 prepare.py
python3 warm.py
ais_bench z256.py --mode perf --num-warmups 0 --debug --work-dir big256
```


### 早期实验版本

服务端运行

```bash
cd /a3
bash setup-source.sh initial
bash start-initial.sh
```

服务就绪后在客户端运行

```bash
cd /a3
python3 prepare.py
python3 warm.py
ais_bench n240.py --mode perf --num-warmups 0 --debug --work-dir ais240
```

## 核对结果

results.csv 按全场输出吞吐降序排列。每行用同名的 .cmd、.tty、.log 和 .png 对照。ais240 是保存原始命令和结果表后的终端回放截图，PR 版本为现场 SSH 终端截图。逐请求时间来自 AISBench SQLite 时间点，记录在 -rows.csv 中。-verified.json 中的 delta 为服务端计数器差值，原生接口不提供逐条缓存及草稿统计。用全场 1048576 个输出 token 除以 Benchmark Duration（秒），然后除以 8 张物理卡。每个请求的 TPOT 取首个 token 到末个 token 的时长除以 1023，再对 1024 条取平均。只验证过固定合成前缀，不代表多样化输入下的准确率或吞吐。
