# DeepSeek-V4.1 Flash 纯 D · 固定并发 512

**H 是性能候选，精度待验证。** 单机 8 卡，CANN 9.2.0，AISBench 3.1.0。两轮合计 6144 条，0 失败，整机输出 20,893.94 tok/s，Mean TPOT 16.485 ms。F 原分支同条件为 18,210.19 tok/s 和 19.158 ms。F、H 各自两轮使用同一热服务。8 条构造输入中有 3 条在两组间没有得到相同的完整 64 token 输出。若要求原分支或尚未完成精度评估，请用 F。

## 复测 H

解压 `pure-D-H.zip`，进入 `pure-D` 目录。环境和权重由复测机提供，版本与依赖见 `environment.md`。在服务器容器中执行以下命令。需要一个新的工作目录。源码只下载一次，保留原分支供 F 对照。

```bash
set -e
sha256sum -c SHA256SUMS
base=c5b9a8f3641f29042ac182c0427de5c7bbc9279f
git clone --filter=blob:none --branch release/20261215 https://github.com/Ascend/sglang.git sglang-F
git -C sglang-F checkout --detach "$base"
git -C sglang-F worktree add --detach "$PWD/sglang-H" "$base"
git -C sglang-H apply --check "$PWD/verify.patch"
git -C sglang-H apply "$PWD/verify.patch"
echo "9a8eeb2766879542316b00a38852a7c0c58157a6a69f95364f5606997fde2ef7  sglang-H/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py" | sha256sum -c -
read -r -p '模型绝对路径 ' MODEL_PATH
export MODEL_PATH SGLANG_PATH="$PWD/sglang-H/python"
bash serve-F.sh
```

F 对照使用 `export SGLANG_PATH="$PWD/sglang-F/python"` 后启动同一个 `bash serve-F.sh`。每次只运行一套服务。脚本沿用 F 组的并行度、默认专家放置、图档、贪心草稿和调度间隔。关闭 EPLB，无静态专家布局文件。服务绑定本机 30000 端口。

## 客户端

另开终端，使用能访问服务端回环地址的 AISBench 环境，进入包内 `pure-D`。重启服务后重新预热。

```bash
set -e
sha256sum -c SHA256SUMS
read -r -p '模型绝对路径 ' MODEL_PATH
export MODEL_PATH
source client.sh
python3 prepare.py
python3 warm.py
ais_bench warm448.py --mode perf --num-warmups 0 --debug
```

正式测试只需要这一行。

```bash
ais_bench d512.py --mode perf --num-warmups 0 --debug
```

两轮归档时分别追加 `--work-dir ../device512`、`--work-dir ../repeat512`。客户端固定 3072 条请求，最大并发 512，服务端在跑上限 448。不限速，温度 0，忽略 EOS。每条重复同一份合成输入，131072 个 token 中前缀命中 130944 个，流式输出 1024 个。每条都命中缓存，按输入 token 数计命中 99.9023%。预热和单独的 1536 条 profiling 窗口均不进入正式结果。

## 数据和验证范围

- 正式轮的 PNG 是现场终端截图。对应的 `-terminal.txt` 是 AISBench 输出末尾的原始统计表。`hprobe.png` 是对采集轮保存的终端输出回放。采集轮只用于定位等待。
- `metrics.json` 和 `requests.zip` 提供逐轮和逐请求数据。吞吐取总输出除以窗口时长之和。AL 是逐请求 `1024 / spec_verify_ct` 的平均值。严格接受率用总正确草稿数除以总提议数。每条都核对了直方图、缓存、长度和每轮 4 个草稿的计数。
- `output-comparison.json` 保存正式轮 AISBench 返回文本的 SHA-256 分布，和短探针相对 F1 的相同前缀长度。短探针固定温度 0、输出 64 个 ID，按序号 0 到 7 分发到对应 DP rank。第 0 条为原输入，其余将最后 72 个 ID 换成序号加 32。F 测 2 轮，H 测 8 轮。序号 2、5、6 两组输出集合没有交集。序号 2 单独固定在 DP2 时 0/43 复现 F，轮流在 8 个 rank 各跑 5 次时有 9/40 复现 F。不能断定差异原因，未完成业务精度验收。
- 可在装有 PyTorch 的环境运行 `python3 check_metadata.py sglang-F sglang-H`。该脚本抽取两份源码中长度刷新和 QLI 读数的实际方法，在 CPU 上对照 960 例。覆盖长度值、类型、填充、有效行和分支选择，不覆盖 NPU 图捕获、并行调度及模型精度。
- `hprobe-steps.csv` 是 8 个 rank 的主机侧采集，时间单位 ns。`hprobe-summary.json` 单位 ms。采集缺少设备 TASK 表，不能用于核算设备算子耗时。F 组原始对照见 [之前的采集](https://github.com/AkiYangDev/sglang/issues/12#issuecomment-7672848343)。

完整结果见 [issue #12](https://github.com/AkiYangDev/sglang/issues/12)。

