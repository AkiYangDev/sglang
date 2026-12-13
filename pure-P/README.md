# 纯 P 复测 | 128K 输入、1 token 输出、零缓存

本包是原生 AISBench 3.1.0 的配置和固定数据。使用支持该模型的 Python 3.12 环境。测试时 `python3` 和 `ais_bench` 必须在同一虚拟环境中，安装好 mmengine、requests 和模型 tokenizer 依赖。服务默认监听本机 127.0.0.1:30000，模型名 dsv4。容器内运行客户端时请确保能访问此端口和模型目录。压测不下载权重。

## 已启动服务

在本目录运行。先把 MODEL_PATH 指向本机已有的 DeepSeek-V4.1-Flash 模型目录。如果使用下面的交互式命令，在提示符后粘贴真实绝对路径。

```bash
read -r -p "模型绝对路径: " MODEL_PATH
export MODEL_PATH
test -f "$MODEL_PATH/tokenizer.json" && ln -s "$MODEL_PATH" tokenizer
sha256sum -c SHA256SUMS
```

每次解压只需创建一次 tokenizer 链接。服务刚启动时，先执行下方预热命令。它向每个 DP rank 定向发送一条请求，共两波，检查每条实际输入与输出长度，并检查零缓存。预热单独计时，首次可能需要编译数分钟。

```bash
(cd warmup && python3 peer_warm.py)
```

服务已预热时，两种入口任选其一。下方命令中的参数与 Python 脚本默认值相同，故也可直接用 `python3 aisbench_test.py`。

```bash
python3 ./aisbench_test.py --input_len 131072 --output_len 1 --data_num 12 --concurrency 8 --request_rate 0.8 --dataset_type normal --dp 8
```

直接使用原生 AISBench 也可以。它读取相同的 p.py 和 normal.jsonl，跳过 Python 脚本的前置检查。

```bash
ais_bench p.py --mode perf --num-warmups 0 --debug
```

- Python 入口只负责检查和传参，实际统计由原生 AISBench perf 完成。它读 /server_info，优先检查 attn_dp_size，并验证禁用 radix 和两条样本应用聊天模板后的 token 数。传 --dp 8 不会改变服务并行度。该版本普通 dp_size 为 1，attn_dp_size 为 8。
- p.py 用配置文件所在路径定位数据和 tokenizer。脚本还支持通过 MODEL_PATH 直接指定模型目录。输出保存在 outputs 下，每次独立目录。固定输入长度、输出长度与数据集类型，仅适用于 131072/1 normal。可改请求数、并发和速率，改变后不属于本次验收条件。
- 数据为两条数学题长文本交替六次。基准采用 12 条、并发上限 8、请求速率 0.8 req/s、流式、temperature=0、ignore_eos=True。核对 Success Requests=12、Failed Requests=0、Max Concurrency=8、Total Input Tokens=1572864、Total Generated Tokens=12，并核对服务端窗口内缓存增量为 0。以 TTFT Average < 15000 ms 为门槛。整机吞吐看 Common Metric 的 Input Token Throughput，单卡除以 8。只生成一个 token，TPOT 不适用。

## 如果还需要启动服务

服务端需另备 8 张空闲 NPU、CANN 9.2.0 和 ATB、torch_npu 2.13.0、sgl_kernel_npu 2026.11.0.post4 及其余依赖。SGLang 使用 Ascend/sglang 的 release/20261215 提交 db8738cf74a6925c85d13e63050ad5dd5a4127d3。另一个终端中执行以下命令，服务就绪后再预热和压测。

```bash
read -r -p "模型绝对路径: " MODEL_PATH
read -r -p "SGLang 源码中的 python 目录绝对路径: " SGLANG_PATH
export MODEL_PATH SGLANG_PATH
bash serve.sh
```

服务参数与验收一致。可移植启动脚本把原机挂载、锁和缓存路径改为环境变量及本机路径，已校验语法和启动参数，未在第二台机器上部署。保留进程级 HCCL_DETERMINISTIC=strict，目标环境需支持此设置。请仅用可信模型目录。权重、镜像、驱动和 Python 依赖均未打包。


## 数据来源

[OpenAI GSM8K test](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) 的 256 条题目按奇偶位置分成两组，分别用换行拼接、重复、截断。两条长文本经服务端聊天模板处理后均为 131072 tokens，交替六次得到 normal.jsonl。仅用于测量性能，未评分。数据许可见 [GSM8K-LICENSE.txt](GSM8K-LICENSE.txt)。
