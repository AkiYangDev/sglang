# 512 并发 · AISBench 原生 CLI

在解压后的 `pure-D` 目录运行。使用 [issue #12](https://github.com/AkiYangDev/sglang/issues/12) 的软件环境。服务端选原分支 F 或单独应用 #1574 的 H，命令相同。包内不含权重、SGLang、AISBench 或补丁。

## 服务端

```bash
read -r -p '模型权重目录绝对路径 ' MODEL_PATH
read -r -p 'SGLang 仓库的 python 目录绝对路径 ' SGLANG_PATH
export MODEL_PATH SGLANG_PATH
bash serve-F.sh
```

## 客户端

使用能访问本机 30000 端口的 AISBench 3.1.0 环境。先校验文件，再创建配置。换目录需重新生成。

```bash
sha256sum -c SHA256SUMS
read -r -p '模型目录绝对路径（含 tokenizer.json） ' MODEL_PATH
export MODEL_PATH
source client.sh
python3 prepare.py
python3 warm.py
ais_bench --mode perf --debug \
  --config-dir ./configs \
  --models sglang_token_ids --datasets fixed_128k \
  --summarizer decode_perf \
  --host-ip 127.0.0.1 --host-port 30000 \
  --path "$MODEL_PATH" \
  --batch-size 448 --num-prompts 448 \
  --max-out-len 1024 --request-rate 0 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true,"return_cached_tokens_details":true,"return_spec_tokens_details":true}' \
  --work-dir ./outputs/warm448
```

## 正式测试

```bash
ais_bench --mode perf --debug \
  --config-dir ./configs \
  --models sglang_token_ids --datasets fixed_128k \
  --summarizer decode_perf \
  --host-ip 127.0.0.1 --host-port 30000 \
  --path "$MODEL_PATH" \
  --batch-size 512 --num-prompts 3072 \
  --max-out-len 1024 --request-rate 0 --num-warmups 0 \
  --generation-kwargs '{"temperature":0,"ignore_eos":true,"return_cached_tokens_details":true,"return_spec_tokens_details":true}' \
  --work-dir ./outputs/f512
```

复测只更换输出目录。检查 Max Concurrency 512、成功 3072、失败 0、Average TPOT < 20 ms。整机生成吞吐取 Common Metric 的 Output Token Throughput。

`prepare.py` 用固定种子 100 生成 131072 个 token ID，校验 SHA-256，写入 3072 条样本索引，并创建模型、数据集、汇总器三个独立配置。模型名 dsv4，stream=True。ais_token_ids.py 继承 VLLMCustomAPI，向 /v1/completions 发送同一条 token ID 序列，并保留缓存与投机统计。性能计算器使用 AISBench 默认实现。
