# 同机八卡整模多模态对照

一组服务独占 8 张 Ascend 950DT。先启动 vLLM Ascend，再切换到 SGLang 调度优化组和默认调度组。每次等上一组结束、设备释放后再启动下一组。三组都用同一目录的 DeepSeek-V4.1-Flash-1214 原始 48 分片。SGLang 两组都包含 [#59860](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a) 和 [#1291 视觉算子](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)。对照用 [vLLM Ascend cf929ec](https://github.com/vllm-project/vllm-ascend/commit/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a) 与[其指定的 vLLM](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/vllm-main-verified.commit) a29e776。

## 直接复算

在本目录用 Python 3.10 以上执行。读取已有结果仅依赖标准库。

```bash
python3 analyze.py
python3 vision_trace.py
```

第一条逐组核对请求体 SHA-256、并发、请求数、输入长度和错误记录，输出每组 TTFT P50（ms），列顺序为 SGLang 默认调度、SGLang 调度优化、vLLM Ascend。完整结果见 [summary.json](summary.json)。第二条读取压缩包中的 DB，计算从第一层视觉 FusedInferAttentionScore 开始到第 32 层同一算子结束的设备区间，可与 [vision-stats.json](vision-stats.json) 核对。

## 资源与开关

| 项目 | SGLang | vLLM Ascend |
| --- | --- | --- |
| 拓扑 | TP 组大小 8，注意力 DP8 × TP1，专家 EP8 | 注意力 DP8 × TP1，专家 EP8 |
| 前端 | 8 tokenizer workers | 8 API servers |
| 设备内存 | 87.5%，页 128，Engram 分片驻留设备 | 87.5%，块 128，Engram 跨 DP 分片驻留设备 |
| 每个 DP rank | 8192 上下文，4096 分块，最多 16 个并行请求 | 8192 上下文，4096 批次预算，最多 16 个并行请求 |
| 运行方式 | eager，关投机、前缀复用、图片预处理和 embedding 缓存 | eager，关投机、前缀复用、图片处理器缓存 |
| 公共资源 | 240 核 CPU 配额，384 GiB 共享内存，OMP/MKL/OpenBLAS 线程数 1，Rayon 8 | 同左 |

启动前加载 [common.sh](common.sh)。两侧均使用 CANN 9.3.0.P036 B226，PyTorch 2.13.0+cpu 和 torch_npu 2.13.0.post1+dev20261216。libascendcl.so 的 SHA-256 为 `585d758c37b6523b15af273add626d25293076a5491e031feeb44bfbc5878c53`，libhccl.so 为 `4b039bb8a671aa8d5fdff4549a9362cf7cb7c124ba7bbb6526da603090099a9c`。公共环境代表启动参数。框架内部进程管理、并行前端的职责、通信实现和算子各有差异。SGLang 的 32768 和 128 按 8 组分摊，vLLM 直接指定每组的值。不同框架对 KV 容量的定义不同。SGLang 调度优化组日志中的逻辑 token 上限为 8,133,888，滑窗池 16,512，C4 池 2,033,472，C128 池 63,546。SGLang 默认调度组对应值为 8,136,704、16,512、2,034,176 和 63,568。vLLM 各 rank 报告 227,771–227,817 token。不能用这两类计数的比值衡量容量。单请求最长输入 2194 token，输出 16 token，整机至多同时有 8 个请求。

启动脚本用于已经具备依赖的环境。SGLang 使用匹配扩展并预加载 libtorch_python 处理符号可见性，vLLM Ascend 使用 quay.io/ascend/vllm-ascend:nightly-main-a5 镜像内原生扩展，镜像摘要 sha256:e4e733514139581a875bc6faa62e0dc3c191cafe84d384c483e7440217fac518。两边的 aiohttp 同为 3.14.5，SGLang 的 Python / Pillow 为 3.12.16 / 11.3.0，vLLM 的为 3.12.13 / 13.0.0。vLLM Python 源码使用上述版本，另补 meteorjson 3.13.0。VLLM_VERSION 指定源码版本以免镜像元数据触发旧版兼容路径。

## 重跑服务

准备完整权重并设置 MODEL_PATH。给服务和采集客户端注入同一个临时 SGLANG_ADMIN_API_KEY，仅 SGLang 需要。保证容器内 /out 可写。每轮选择一个 tag，在同一容器的两个终端使用相同值。

```bash
# 终端一
tag=vl  # 另两轮分别取 sg 和 sg-default
bash "launch-${tag}.sh"
```

```bash
# 终端二，确认模型列表返回 dsv41
tag=vl
curl -fsS http://127.0.0.1:30481/v1/models
for mode in warmup check bench repeat png profile; do
  python3 client.py "$tag" "$mode" --images ./images --results ./results || break
done
```

客户端需要 aiohttp 和 Pillow。六张输入图片的文件名、尺寸和哈希见[原始测试说明](../README.md)及 [sg97.json](../sg97.json)，图片和权重未重新分发。客户端在发请求前完成文件读取和 base64 编码，整模计时包含服务端解析、图像解码、预处理、视觉编码、语言模型和流式返回。

- 每组先预热。正式计时为闭环固定并发，收到完整响应后立即补请求，不限速。C1 四种 JPEG 各 20 条，C8 四种 JPEG 正序与反序各 32 条，C8 两种 PNG 各 32 条。共 400 条。正反序指场景执行顺序，单个请求内的图片顺序固定。
- 温度为 0，关闭思考，忽略 EOS，固定生成 16 token。另有九道问答允许自然结束。问答、预热和 profiling 均不计入性能。
- TTFT 从发起 HTTP POST 到首个非空 content。TPOT 为末段与首段内容到达时间差除以 15。E2E 到流式响应结束。P50 为中位数，P95 取按耗时升序的第 ceil(0.95 × n) 个。合并两轮时直接汇集请求，输出吞吐按总输出 token 除以各计时窗口秒数之和。
- 缓存字段 null 表示响应未提供该值。vLLM 同时禁用前缀和处理器缓存时，[按请求和图片位置分配标识](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/renderers/base.py#L1123-L1142)。SGLang 另关闭设备和主机图像 embedding 缓存。
- profiling 单独发送 8 个并发的单图请求，各生成 2 token。解压后用 MindStudio Insight 打开 DB，定位第 16 次 npu::npu_fused_infer_attention_score。全景窗口 1100 ms，局部窗口 42 ms。截图用于定位，正式延迟均来自关闭采集的客户端。各 rank 的调度记录由 trace.py 从 DB 提取。SGLang 的 delay_ms 对应图像预填充所在 scheduler.run_batch 返回与同序 scheduler.process_batch_result 开始之间的主机间隔，其中可包含下一批提交，不能等同于 NPU 空闲时间或直接从 TTFT 扣除。
