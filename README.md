# Ascend 910C · DeepSeek V4.1 Flash 128K/1K

单机 8 张物理卡，CANN 9.2。服务环境和 AISBench 3.1.0 客户端共享网络和工作目录 `/a3`，两边把权重挂载到 `/weights`。在空目录解压复测文件，使用 [issue #15](https://github.com/AkiYangDev/sglang/issues/15) 中的配置。每次只启动一个服务。

## 服务端

```bash
cd /a3
bash setup-source.sh adaptive512
bash start-adaptive512.sh
```

## 客户端

服务就绪后运行。每次切换服务都要重新预热。

```bash
cd /a3
python3 prepare.py
python3 warm.py
ais_bench z512.py --mode perf --num-warmups 0 --work-dir adaptive512
```

## 对照组

每行依次列出源码准备、启动和已预热后的压测命令。不同服务复测时使用各自的结果目录名。

- `bash setup-source.sh adaptive512` → `bash start-adaptive512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir adaptive512`
- `bash setup-source.sh dual512` → `bash start-dual512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir dual512`
- `bash setup-source.sh mix320` → `bash start-mix320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir mix320`
- `bash setup-source.sh seat320` → `bash start-seat320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir seat320`
- `bash setup-source.sh buffer320` → `bash start-buffer320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir buffer320`
- `bash setup-source.sh page320` → `bash start-page320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir page320`
- `bash setup-source.sh cad320` → `bash start-cad320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir cad320`
- `bash setup-source.sh big256` → `bash start-big256.sh` → `ais_bench z256.py --mode perf --num-warmups 0 --debug --work-dir big256`

## 证据

`python3 verify-results.py` 根据 results.csv 和按请求导出的时间戳独立复算指标。每轮保留原始日志、终端录制、现场 SSH 截图及服务计数器汇总。整机吞吐只计输出，全场含爬升、排队、收尾，单卡按 8 张物理卡折算。100% 指请求命中，每条复用 130944 个 token，重算末尾 128 个。

三个 patch 均在 release/20261215 的 176f8847 上独立应用，无需互相叠加。r11 是 7d26a5fd 的运行时改动。r18 额外优化候选页和回放页表。r20 对应 PR 2aa6d7c8 的运行时代码，包含修复 lint 所需的单行导入。
