# Ascend 910C · DeepSeek V4.1 Flash 128K/1K

单机 8 张物理卡，CANN 9.2。服务环境和 AISBench 3.1.0 客户端共享网络和工作目录 `/a3`，两边把权重挂载到 `/weights`。在空目录解压复测文件，使用 [issue #15](https://github.com/AkiYangDev/sglang/issues/15) 中的配置。每次只启动一个服务。

## 服务端

```bash
cd /a3
bash setup-source.sh jointthree1024
bash start-jointthree1024.sh
```

## 客户端

服务就绪后运行。每次切换服务都要重新预热。以下三个结果来自同一服务。先跑一轮 C512，随后连续跑两轮 C1024，每轮使用不同的输出目录，分别完整计时。复测 jointrepc512 时先完整跑完 jointwide512。每轮前的 check_output.py 只校验固定样本，不进入吞吐计时。

```bash
cd /a3
python3 prepare.py
python3 warm.py
python3 check_output.py
ais_bench z512.py --mode perf --num-warmups 0 --work-dir jointeven512
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir jointthree1024
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir jointconfirm1024
```

## 对照组

每行依次列出源码准备、启动和已预热后的压测命令。不同服务复测时使用各自的结果目录名。

- `bash setup-source.sh jointthree1024` → `bash start-jointthree1024.sh` → `ais_bench z1024.py --mode perf --num-warmups 0 --work-dir jointthree1024`
- `bash setup-source.sh jointconfirm1024` → `bash start-jointconfirm1024.sh` → `ais_bench z1024.py --mode perf --num-warmups 0 --work-dir jointconfirm1024`
- `bash setup-source.sh jointeven512` → `bash start-jointeven512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir jointeven512`
- `bash setup-source.sh jointrepc512` → `bash start-jointrepc512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir jointrepc512`
- `bash setup-source.sh jointpair512` → `bash start-jointpair512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir jointpair512`
- `bash setup-source.sh jointbig512` → `bash start-jointbig512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir jointbig512`
- `bash setup-source.sh mix320` → `bash start-mix320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir mix320`
- `bash setup-source.sh jointwide512` → `bash start-jointwide512.sh` → `ais_bench z512.py --mode perf --num-warmups 0 --work-dir jointwide512`
- `bash setup-source.sh buffer320` → `bash start-buffer320.sh` → `ais_bench z320.py --mode perf --num-warmups 0 --debug --work-dir buffer320`

## 证据

`python3 verify-results.py` 根据 results.csv 和按请求导出的时间戳独立复算指标。每轮保留原始日志、终端录制、现场 SSH 截图及服务计数器汇总。整机吞吐只计输出，全场含爬升、排队、收尾，单卡按 8 张物理卡折算。100% 指请求命中，每条复用 130944 个 token，重算末尾 128 个。

三个 patch 均在 release/20261215 的 176f8847 上独立应用，无需互相叠加。r11 是 7d26a5fd 的运行时改动。r18 额外优化候选页和回放页表。r20 对应 PR 2aa6d7c8 的运行时代码，包含修复 lint 所需的单行导入。
