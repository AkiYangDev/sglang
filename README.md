# Ascend 910C 单机 8 卡，128K/1K 共享前缀纯 Decode

2026-12-17，DeepSeek V4.1 Flash 1017 W4A8，CANN 9.2 B069.post2。使用 Ascend/sglang release/20261215 的 f009ce98 与 [PR #1599](https://github.com/Ascend/sglang/pull/1599) 的 d8b02add。TP16、DP16、EP16，动态 EPLB，CPU Engram。两次实测都在同一热服务上完成。

| 轮次 | Mean TTFT ms | Mean TPOT ms | Mean E2E ms | 输出 tok/s | 每物理卡 tok/s |
|---|---:|---:|---:|---:|---:|
| [首轮](run1/terminal.log) | 12159.2 | 16.5 | 28997.9 | 16599.00 | 2074.88 |
| [复测](run2/terminal.log) | 12136.5 | 16.5 | 29066.4 | 16547.25 | 2068.41 |

实际使用 [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/768058dd651130e32cda787fba187bf437637846) 调用 AISBench 3.1.0。原生复测保留运行时导出的 datasets、models 和 summarizer，去掉机器路径和任务时间戳。prefix-line.gz 是生成后的单行数据，源自 [GSM8K](https://github.com/openai/grade-school-math) 的同一道题，种子 263。prepare.py 核对原始行 SHA256，在本地展开约 1.1 GiB 的正式数据，另写 16 条预热数据。不会修改 AISBench 安装目录。

在已安装 CANN、ATB、torch 和 torch_npu 2.13、匹配 NPU 算子包的容器内解压，先按 [Issue 15](https://github.com/AkiYangDev/sglang/issues/15) 获取服务代码。设置 SGLANG_PATH 指向仓库根目录，MODEL_PATH 指向模型目录，终端一执行 `bash start.sh`。

终端二在解压目录下执行以下命令。把 /weights 改为含 tokenizer.json 的权重目录。两个终端使用同一网络命名空间。

```bash
set -eo pipefail
export MODEL_PATH=/weights
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prepare.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
curl -fsS http://127.0.0.1:30000/metrics > before.prom
ais_bench perf.py --mode perf --num-warmups 0 --debug --work-dir result 2>&1 | tee result.log
curl -fsS http://127.0.0.1:30000/metrics > after.prom
```

只统计正式轮。每轮 2432 成功、0 失败、2490368 个输出 token。整机 Output Token Throughput 除以 8。run1 和 run2 各保留原始终端结果表、日志回放截图、客户端明细检查、服务器计数器及逐批缓存。前缀完全相同，末页重算 128 token，每条缓存 130944。严格草稿接受率未采集，输出 token 除以验证次数为 5.1921。
