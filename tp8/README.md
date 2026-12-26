# 八卡视觉路径复现

基于[单卡实验的版本、权重和输入](../README.md)，每个进程绑定一张 Ascend 950DT。八个进程都接收完整的同一批图片，分别执行处理器。SGLang 开启 #1291 的可选融合，调用 #59860 的 encode_images_parallel，使用 8 个 rank 组成的真实 HCCL 通信组。vLLM Ascend 调用当前版本的 _process_image_input，每卡独立完成整份视觉计算。这是八进程同步测试，未启用 vLLM 服务端 TP8 分片。

## 离线复算

在此目录运行 `python3 summary.py`。脚本核对各自参考输出、跨卡哈希、两侧 embedding 长度和样本数，写入 summary.json。每行依次为场景、两边 P50、相对降幅百分比、两边处理器返回后平均耗时、SGLang 两轮各自 P50 和 SGLang 八卡中最高的单卡 P50。时间均为 ms。

- results 下每个文件代表一次运行的一个 rank。raw 每行的三个值依次为处理器耗时、处理器返回至同步完成耗时和总耗时。每轮每场景先预热 8 次，再测 20 次。P50、P95 使用 rank 0 两轮合计 40 条数据，P95 取排序后第 38 条。rank_p50 按卡分别统计。
- 每轮每场景对首尾输出做检查，保存末次与本框架本地路径的逐元素差异及哈希。两个框架的张量长度一致，未要求两个框架逐位相等。重复图片按输入次数保留。
- 计时前用 Gloo 对齐起点，计时内包含该 rank 的图像处理、编码、必要通信和设备同步，不含跨 rank 结束屏障。三个时间值不能解释为纯 CPU、纯设备和二者之和。SGLang 处理器使用 128 个固定文本 token 加图像占位，vLLM 直接调用视觉处理器。两边都不计文本分词、模型加载、调度和 HTTP。

## 八卡复测

依照上级 README 设置 MODEL_PATH、IMAGE_DIR，使用新的 RESULTS 目录。原测试容器 CPU 配额为 160 核。各框架环境按下列顺序独立运行，通信接口按环境设置。

```bash
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=8 TASK_QUEUE_ENABLE=1
export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=0
export VLLM_USE_V2_MODEL_RUNNER=1
export RESULTS="$PWD/new-results"
bench() {
  MODE="$1" TAG="$2" python3 -m torch.distributed.run --standalone --nproc-per-node 8 bench_tp8.py
}
bench pr sg8
bench vl vl8
bench vl vl8rep
bench pr sg8rep
```

## 时间线

首轮正式计时后单独采集 rank 0。解压 sg8.zip 和 vl8.zip，用 MindStudio Insight 打开各自的 ascend_pytorch_profiler_0.db。每个场景各 3 次，*-profile.json 中 wall 为标记区间耗时，fia 和 comm 分别给出注意力及通信的次数与累计耗时，单位 ms。区间可能重叠。截图选三次中 wall 居中的一次。同一行使用相同时间窗。

| 场景 | SGLang 标记 | vLLM Ascend 标记 | 窗口 |
| --- | --- | --- | --- |
| 单图 | sg8_single_0 | vl8_single_1 | 55 ms |
| 三张小图 | sg8_triple_2 | vl8_triple_1 | 85 ms |
| 大图 | sg8_large_2 | vl8_large_2 | 225 ms |
| 混合三图 | sg8_mixed_2 | vl8_mixed_0 | 380 ms |
