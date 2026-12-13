# 固定客户端并发 512 的复测

**推荐先跑 F 组。** 在下文第一节把启动行替换为 `bash serve-F.sh`，正式测试使用 `d512.py`。

使用下文同一套环境和准备步骤。各组都保持服务端最多 448 条同时运行，TP8、Attention DP8、EP8，客户端 3072 条请求、并发 512、不限速，温度为 0。使用默认专家放置，无静态布局文件或动态 EPLB。每次只启动一套服务，换组后先重新预热。

| 组 | 服务端命令 | 每轮候选 / 验证宽度 | 每卡分发容量 | 贪心草稿 | Prefill 间隔 |
|---|---|---:|---:|---|---:|
| B | `bash serve-B.sh` | 4 / 5 | 288 | 默认关闭 | 64 |
| C | `bash serve-C.sh` | 3 / 4 | 224 | 默认关闭 | 64 |
| D | `bash serve-D.sh` | 4 / 5 | 288 | 开 | 64 |
| E | `bash serve-E.sh` | 5 / 6 | 336 | 开 | 64 |
| F | `bash serve-F.sh` | 4 / 5 | 288 | 开 | 70 |

在干净的服务端 shell 里设置下文两项路径，用上表命令替换启动行。B、C 依赖分支默认值，请先 `unset SGLANG_DSPARK_USE_GREEDY_DRAFT`。D、E、F 显式设置该变量为 1。客户端完成第二节后执行以下两行。第一行只做预热，第二行是正式测试。

```bash
ais_bench warm448.py --mode perf --num-warmups 0 --debug
ais_bench d512.py --mode perf --num-warmups 0 --debug
```

脚本中 `--chunked-prefill-size 32768` 在启用 Attention DP8 后，服务端报告的有效值为 4096。脚本中 `--prefill-decode-interval` 的单位是调度轮次。每次处理输入后，调度器通常会先连续生成指定轮数，再考虑接纳下一批输入。小批次有例外。每条请求前缀命中 130944 个 token，仍需处理 128 个输入 token。

本次比较针对同一条合成输入，不做模型精度验收。候选长度及草稿策略会影响接受分布，实际业务应重新验证。原始统计和截图见 [issue #12](https://github.com/AkiYangDev/sglang/issues/12)。

---

# DeepSeek-V4.1-Flash 纯 D 复测

单机 8 张 Ascend NPU，CANN 9.2.0、ATB、torch / torch_npu 2.13.0、sgl_kernel_npu 2026.11.0.post4。SGLang 使用 [Ascend/sglang 的 release/20261215 提交 c5b9a8f3](https://github.com/Ascend/sglang/commit/c5b9a8f3641f29042ac182c0427de5c7bbc9279f)。服务和客户端都使用 Bash。准备好可信权重、匹配的驱动及依赖。客户端用 Python 3.12 和 AISBench 3.1.0。包内不含上述环境或模型。

## 一、启动服务

在服务容器进入解压后的 pure-D 目录。使用 B 组时执行下列命令。对照 A 组把最后一行换为 `bash serve-A.sh`。两者均绑定本机 30000 端口，只运行一组。服务进程保留了 `HCCL_DETERMINISTIC=strict`，需要环境支持，启动前检查 8 卡空闲。

```bash
read -r -p '模型绝对路径 ' MODEL_PATH
read -r -p 'SGLang 源码中的 python 目录绝对路径 ' SGLANG_PATH
export MODEL_PATH SGLANG_PATH
bash serve-B.sh
```

A 组为轮询分发、最大 768 条在跑、最大图档每卡 96、间隔 40。B 组按在途请求数分发、最大 448 条在跑、最大图档每卡 56、间隔 64。均不加载静态专家布局。两份脚本只调整了路径、目录和换行以便移植。

## 二、在客户端准备并预热

客户端需要能访问服务的 `127.0.0.1:30000`。在同一网络命名空间另开终端，进入解压后的 pure-D 目录。使用已安装好 AISBench 的客户端环境，避免与占用 NPU 的服务端进程混用。运行目录需要可写。

```bash
sha256sum -c SHA256SUMS
read -r -p '客户端可访问的模型绝对路径 ' MODEL_PATH
export MODEL_PATH
source client.sh
python3 prepare.py
python3 warm.py
```

`prepare.py` 重建固定的 131072 个 ID，校验 SHA-256，创建 tokenizer 符号链接和 3072 条样本索引，并按当前目录生成 AISBench 配置。换目录后重新运行。`warm.py` 从服务端检查 EPLB、并行度和缓存等设置，再为每个 DP rank 发送两轮各一条请求。第二轮每条应显示 130944 个缓存命中 token。重启服务后要重新预热。

## 三、运行 AISBench

同一终端中执行。重开终端需重新执行 `source client.sh`。先按实测流程进行一轮 448 条高并发预热，再选正式档位。高并发预热不计入正式窗口。

```bash
ais_bench warm448.py --mode perf --num-warmups 0 --debug
ais_bench d512.py --mode perf --num-warmups 0 --debug
```

文件名中的数字是客户端并发。正式每轮发 3072 条，`request_rate=0`，同一固定输入，温度 0，流式输出 1024 tokens，忽略 EOS。`ais_token_ids.py` 把样本索引映射为 token ID，并只在原生流式解析完成后读取返回的缓存与投机统计。使用 AISBench 原生性能计算器。输入可由 `random.Random(100).choices(range(129280), k=131072)` 重建。

查看 Common Metric 中的 Output Token Throughput，单卡结果除以 8。不要把计入缓存输入的 Total Token Throughput 当作生成速度。应核对总请求数、失败数、输入输出长度、逐请求缓存和 Mean TPOT。验收要求平均 TPOT 严格小于 20 ms。

详见 [测试记录及原始终端输出](https://github.com/AkiYangDev/sglang/issues/12)。
