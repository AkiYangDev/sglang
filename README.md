## 512 并发、2048 条请求的稳态复测 · 2026-12-17

**原生 AISBench 稳态单卡输出 2273.96 tok/s，平均 TPOT 19.0 ms。** 同一轮全程单卡 1823.94 tok/s。2048 条全部成功，0 失败。下表按 8 张物理卡折算，时延均为平均值。

| 统计范围 | 请求数 | 时长 (s) | TTFT (ms) | TPOT (ms) | E2E (ms) | 整机输出 (tok/s) | 单卡输出 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AISBench 稳态 | 1534 | 86.348 | 11902.4 | 19.0 | 31362.9 | 18191.64 | **2273.96** |
| 同轮全程复算 | 2048 | 143.724 | 11430.5 | 19.1 | 30923.1 | 14591.53 | **1823.94** |

Ascend 910C × 8，DeepSeek-V4.1-Flash-1017 W4A8，CANN 9.2 B069.post2。沿用下方每组上限 21 的配置，基于 [release/20261215 的 f009ce98](https://github.com/Ascend/sglang/commit/f009ce98cb55440a35375756a4e05fc311159e90) 加 [PR #1599](https://github.com/Ascend/sglang/pull/1599)。本轮重新启动服务，启用动态 EPLB。16 个 DP 分组均回读到 21。

![AISBench 稳态终端截图](terminal.png)

### 稳态截图和全程数据从哪里来

本轮只发压一次。最初通过 Python 导入稳态统计器，AISBench 在保存配置后丢失了汇总器的类型，2048 条请求完成后出表报错。改用包中的完整类路径，再执行 `ais_bench perf.py --batch-size 512 --mode perf --num-warmups 0 --debug --work-dir result --summarizer stable_stage --reuse 20261217_043622`，直接读取本轮明细生成上面的终端结果，没有再次发请求。复测新一轮时无需加 `--reuse`。下载复测包后可运行 `python3 check.py`，从逐请求时间戳复算两行结果。

- AISBench 3.1.0 的 `stable_stage` 从客户端并发第二次达到 512 开始，到最后一次达到 512 结束。本轮是第 21.806 至 108.154 秒。计入这段时间内**发起**的 1534 条请求，包含它们在窗口结束后生成的 token。稳态吞吐按这些请求的完整输出量除以窗口时长计算。
- 全程按首条发出至最后一条结束计时，计入全部 2048 × 1024 个输出 token。与下方历史全程结果比较时，请使用本轮的全程行。两行取自同一轮请求，稳态与全程的差值不能算作优化收益。
- 正式轮复用同一条 GSM8K 合成输入，速率上限 320 请求/秒，流式返回。每条输入 131072、输出 1024。服务端逐批核对，每条复用 130944，末页 128 个 token 重算，实测缓存占比 99.9023%。预热 16 条各生成 1 个 token，单独计时。
- 全程 AL 为 5.2537，按服务端输出 token 数除以验证次数计算。严格草稿接受率未采集（`NOT_OBSERVED`）。

### 如何复测

已有这次稳态包、服务已就绪且预热完成时，直接执行这一行。相比原命令只在末尾增加了 `--summarizer stable_stage`。

```bash
ais_bench perf.py --batch-size 512 --mode perf --num-warmups 0 --debug --work-dir result --summarizer stable_stage
```

请用稳态包中的 `perf.py`。旧版配置文件写死了全程统计器，在本次 AISBench 3.1.0 环境中会覆盖命令行选择。新版用完整类路径指定 AISBench 自带的 `StablePerfMetricCalculator`，数据集、模型和发压参数保持一致。结果表的 Stage 列应显示 `stable`。

<details>
<summary>从头复测，依次在同一台机器的两个终端执行</summary>

解压后两个终端都进入包目录，按挂载位置修改模型路径。环境使用 CANN 9.2 B069.post2、ATB、torch 与 torch_npu 2.13、sgl_kernel_npu 2026.11.0.post4 和 AISBench 3.1.0。终端一启动服务。

```bash
set -eo pipefail
git init -q sglang
git -C sglang fetch --depth=1 https://github.com/Ascend/sglang.git d8b02add6afb46355665fddacc7e4c884c8eaafc
git -C sglang checkout --detach FETCH_HEAD
export SGLANG_PATH="$PWD/sglang" MODEL_PATH=/weights
bash start.sh 2>&1 | tee service.log
```

日志出现 `The server is fired up` 后，在终端二将分组上限设为 21，检查 16 组回读值，准备数据、预热并压测。启动脚本在当前目录保存仅本用户可读的临时管理密钥 `.admin`，请勿分享该文件。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 set_cap.py
python3 prepare.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench perf.py --batch-size 512 --mode perf --num-warmups 0 --debug --work-dir result --summarizer stable_stage
```

包内保留了原始 [GSM8K](https://github.com/openai/grade-school-math) 合成样本，来源为 [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/768058dd651130e32cda787fba187bf437637846)，种子 263。`prepare.py` 校验并展开样本，写入本地路径。压测和稳态统计由 AISBench 完成。

</details>
