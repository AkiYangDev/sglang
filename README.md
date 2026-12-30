# DeepSeek V4.1 Flash 16K Prefill 对照

这里记录 2026-12-30 的一轮三版实测。三个 PR 的测试提交为 #61681 `1cc38c2a`、#63113 `6b98f7a0`、#63114 `13f2e625`。后续新增的 MegaMHC 直接写入路径不在这轮数据里。

| 运行名 | 实现 | 整机输入 tok/s | 单卡输入 tok/s | 平均 TTFT / E2E (ms) |
|---|---|---:|---:|---:|
| basep16c | 社区主线 25e6957d，CANN MegaMoE | 55,628.42 | 6,953.55 | 5,938.54 |
| refhtp16c | 移植 1202 的 MoE 相关代码 | 76,861.25 | 9,607.66 | 4,335.45 |
| stackp16c | 三条 PR 组合 | 77,830.82 | 9,728.85 | 4,253.95 |

每版每批 32 条，4 个计时批次均使用同一组随机 token ID，每条输入 16,384、输出 1。每版 128 条成功，前缀命中和回退均为 0。首个 token 即完成，TPOT 不适用。整机输入吞吐按 2,097,152 除以四批请求的客户端累计秒数计算。批间生成数据、暖机与单独的 profiling 批次不计时。一次批量 HTTP 请求并行提交 32 条序列，TTFT 包含同批排队时间。

## 运行环境

8 张 Ascend 950DT，每卡 32 个 AI Core，CANN 9.3.0.P250，Python 3.12，torch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216。DeepGEMM-Ascend 源码版本为 [e6f54c1](https://github.com/AkiYangDev/DeepGEMM-Ascend/tree/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3)。服务使用的 ARM64 wheel 如下。

```text
sgl_deepgemm_ascend-0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl
SHA256 91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88
```

[prepare.sh](prepare.sh) 固定了主线和三个 PR 的完整提交，按顺序合并并检查 Git 文件树。[make_ref.py](make_ref.py) 从 [1202](https://github.com/randgun/sglang/tree/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769) 提取路由、专家执行和分块相关实现，适配到相同框架。没有切换 Attention。32 核 EP8 环境未准备 URMA V0 通道，参考版强制低延迟 Combine 时 Decode 图捕获失败。refhtp16c 在适配层指定通用 Combine，Prefill 原本就用通用 Combine。这组数据只覆盖 Prefill。

## 复现

使用配好上述依赖的八卡环境，在本目录准备源码和 wheel。将模型目录和 wheel 路径替换为本机实际值。只在单机回环接口运行，启动和客户端使用同一个临时管理密钥。

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
export WHEEL=/path/to/sgl_deepgemm_ascend-0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl
echo "91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88  $WHEEL" | sha256sum -c -
python3 -m pip install --no-index --no-deps --target="$PWD/pkg" "$WHEEL"
bash prepare.sh
export SGLANG_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
```

依次设置 `run=stackp16c`、`run=refhtp16c`、`run=basep16c`。每次先退出上一轮服务，确认端口与八卡都已释放。[launch.sh](launch.sh) 是完整启动脚本，[sizes.sh](sizes.sh) 展开服务参数。

```bash
run=stackp16c
mkdir "run-$run"
bash launch.sh "$run" >"run-$run/server.log" 2>&1 &
server=$!
# 等待 server.log 出现 The server is fired up and ready to roll! 后执行
(cd "run-$run" && python3 -u ../bench.py 16384 1 32 2>&1 | tee client.log)
# 看到 DONE 后停止这次启动的服务
kill -TERM "$server"
wait "$server"
```

[bench.py](bench.py) 直接调用 SGLang 的流式 `/generate`。只跑性能可加 `COLLECT=0`。每版第 1 批暖机，接着 4 个 measure 批次。最后另发一批采集 4 步 Prefill。查看原始输出请打开各运行名的 `-client.log` 和 `-results.jsonl`。后者保留逐条时延、输入摘要、输出摘要和各批计时。HBM 文件是按时间抽样的整卡占用。

## MindStudio Insight

解压每个 `-rank0.zip`，在 MindStudio Insight 打开 `ASCEND_PROFILER_OUTPUT/trace_view.json`。三张图均为 rank 0，29 ms 窗口，选中单个 MegaMoE 调用。各版 `-all-ranks.zip` 保存八个 rank 的算子统计。

[intervals.csv](intervals.csv) 每行是同一条流上 RMSNorm 结束到 MhcPost 开始的耗时，含中间的路由、专家计算和等待。每版 8 个 rank × 4 步 × 40 层，共 1,280 段。部分 rank 在采集边界出现秒级长等待，见 [operators.csv](operators.csv) 中均值与中位数的差异。完整保留这些样本。端到端收益以未开启 profiling 的四批实测为准。
