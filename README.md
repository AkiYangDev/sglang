# DSV4.1 Flash 纯 P · 128K/1 · 零缓存 · CANN 9.2.0

**三轮都通过了 Mean TTFT < 15 s 的验收。** 36 条请求全部成功，平均 TTFT **13.599 s**，最慢一条 **14.679 s**。按三个测试窗口合并，整机输入吞吐 **52,260.02 tok/s**，单卡 **6,532.50 tok/s**。

[下载复测包](./pure-P-aisbench.zip) · [下载结果包](./pure-P-cann92-results.zip) · [启动脚本](./pure-P/serve.sh) · [AISBench 配置](./pure-P/p.py) · [逐请求数据](./results)

## 测试条件

- 单机 8 卡 Ascend NPU，TP8、attention DP8、EP8，关闭 CP、投机、图模式和 radix cache。每卡 prefill chunk 为 8192，8 个 tokenizer worker。进程配置 `HCCL_DETERMINISTIC=strict`。
- [Ascend/sglang · release/20261215 · db8738cf](https://github.com/Ascend/sglang/commit/db8738cf74a6925c85d13e63050ad5dd5a4127d3)，使用原始代码，未叠加 [Ascend/sglang#1571](https://github.com/Ascend/sglang/pull/1571) 的 CP 补丁。PyTorch / torch_npu 2.13.0，sgl_kernel_npu 2026.11.0.post4，AISBench 3.1.0。
- `normal` 为两条长文本交替六次，题目来自 [GSM8K test](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)。计入聊天模板后每条输入 131072 tokens，输出 1 token。每轮 12 条，峰值并发 8，配置请求速率 0.8 req/s。每轮服务端新增 1,572,864 个输入 token，缓存命中 0。
- 两波预热各 8 条，单独计时。下表只统计热服务的正式请求。输出只有一个 token，TPOT 不适用。

## AISBench 实测

| 轮次 | Mean TTFT (ms) | Max TTFT (ms) | Mean E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) | 窗口 (s) | 失败 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [原生 CLI](./results/dp8_r1_c8-terminal.txt) | 13656.69 | 14678.53 | 13656.93 | 50146.19 | 6268.27 | 31.366 | 0 |
| [换目录复测](./results/dp8_r2_c8-terminal.txt) | 13500.85 | 14389.60 | 13501.04 | 51727.49 | 6465.94 | 30.407 | 0 |
| [Python 参数入口](./results/dp8_r3_c8-terminal.txt) | 13639.14 | 14416.20 | 13639.34 | 55152.66 | 6894.08 | 28.518 | 0 |
| **9.2 三轮合并** | **13598.89** | **14678.53** | **13599.10** | **52260.02** | **6532.50** | **90.291** | **0** |
| 9.3 beta.1 三轮对照 | 13073.06 | 14169.35 | 13073.45 | 54722.83 | 6840.35 | 86.227 | 0 |

整机吞吐取 AISBench 的 `Input Token Throughput`，合并值按总输入量除以三轮窗口之和计算。两种入口都调用原生 AISBench。第三轮窗口最短，单轮峰值不足以说明入口本身影响性能。

与 9.3 对照相比，9.2 平均 TTFT 增加 525.83 ms，整机输入吞吐低 4.50%。两组代码版本和 HCCL 设置有差异，不能单独归因于 CANN。测试时有 4 张卡报告设备告警，未确认对性能的影响。

## 复测命令

解压复测包，在 `pure-P` 目录运行。需要本机已有模型权重、SGLang 源码和对应依赖。服务已就绪时可以直接进行预热和压测。

**服务端** · [完整启动参数](./pure-P/serve.sh)

```bash
read -r -p "模型目录绝对路径: " MODEL_PATH
read -r -p "SGLang 源码下 python 目录的绝对路径: " SGLANG_PATH
export MODEL_PATH SGLANG_PATH
bash serve.sh
```

**客户端** · 服务默认为本机端口 30000，模型名 `dsv4`。首次解压后执行一次以下准备和预热步骤。

```bash
sha256sum -c SHA256SUMS
read -r -p "模型目录绝对路径: " MODEL_PATH
export MODEL_PATH
ln -s "$MODEL_PATH" tokenizer
(cd warmup && python3 peer_warm.py)
```

按本轮参数测试，可直接执行 `python3 aisbench_test.py`。展开后的命令如下。

```bash
python3 ./aisbench_test.py --input_len 131072 --output_len 1 --data_num 12 --concurrency 8 --request_rate 0.8 --dataset_type normal --dp 8
```

也可以直接用原生 CLI。

```bash
ais_bench p.py --mode perf --num-warmups 0 --debug
```

`--dp 8` 校验服务端 `attn_dp_size=8`，不会改变服务端配置。两种入口都在同一节点实测过。复测包的服务脚本只调整了本机路径、锁和缓存目录，尚未在第二台机器验证。

## 第三轮终端截图

图片根据 AISBench 终端日志回放生成。[第一轮](./screenshots/dp8_r1_c8.png) · [第二轮](./screenshots/dp8_r2_c8.png) · [第三轮日志](./results/dp8_r3_c8.log)

![第三轮 AISBench 终端结果](./screenshots/dp8_r3_c8.png)

结果包保留脱敏日志、原生表格、CSV、逐请求时延和三轮截图。解压后执行 `python3 results/verify.py` 可复算各轮 TTFT 和吞吐。
