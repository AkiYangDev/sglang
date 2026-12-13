# 原生 AISBench · 每卡上限 48 与草稿收益检查

[原生 CLI、输入和验收方法](https://github.com/AkiYangDev/sglang/issues/12) · [原服务启动与补丁说明](https://github.com/AkiYangDev/sglang/tree/5648da974b838ebdf9293ac56d41bd66c77d515c)

M 和复测 N 沿用同一热服务，把 `pp_max_micro_batch_size` 从 44 调为 48，读取 8 个 rank 的生效值后再跑。客户端仍为 512 并发、3072 条、速率 0。服务端 8 个分词进程、TP8、Attention DP8、EP8、默认专家放置，关闭 EPLB。`serve-M.sh` 提供等效启动参数，未另做冷启动实测。要重新测试时使用前述启动说明，把最后一行替换为 `bash serve-M.sh`。需要使用含 #1574 的源码，精度待验证。

- `M.png`、`N.png` 分别是首轮和复测运行期间跟随原始日志的终端截图。`M.txt`、`N.txt` 是 AISBench 输出的原始统计表。`M.json`、`N.json` 包含逐轮复算、缓存和配置记录。`formal.sh` 只有原生测试命令。
- `step-summary.json` 中 512 是原生文本 H 基线，i、j、k、r、m、n 分别是每卡上限 56、40、44、44、48、48。计数均取正式窗口前后服务端指标之差。每次 Decode 图执行承载的请求数按 `spec_verify_calls_total / sum(cuda_graph_passes_total{mode="decode_cuda_graph"})` 计算。每步折算耗时为整轮毫秒数除以每卡平均 Decode 图执行次数，包含接收请求、调度、输入处理和尾部排空。该值不能当作设备算子耗时。
- `K-probe.json` 是独立草稿诊断。沿用 K 和 AISBench 原始文本，在 64 个客户端线程中发送 128 条流式请求，温度 0、忽略 EOS、每条输出 1024。使用 `return_spec_tokens_details`、`return_cached_tokens_details` 和 `stream_options.include_usage`。每行 `counts[i]` 表示接受了 i 个草稿的验证轮数。每条核验 131072 输入、130944 命中、1024 输出，以及验证轮数、提议数和正确草稿数。正式 512 并发窗口没有采集逐请求接受直方图，不能直接使用这份样本替代。

