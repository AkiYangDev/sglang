# Ascend 910C 上的视觉编码计时

用 Python 3 运行 `python check.py`。不需要 NPU。脚本只读取随附文件。

- `vision_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json` 保留六个主机标记、三条流的 3,696 条计算任务及轨道信息，供 MindStudio Insight 打开。事件保留原始名称、时间和持续时间，省略通信、同步及其他主机调用。请勿用摘录里的空白判断设备空闲。
- `kernel_details.csv` 和 `op_statistic.csv` 是该次 rank 0 的原始导出。其覆盖范围比 JSON 大。按任务开始时刻归入左闭右开的窗口。旧组为 native_0_*，新组为 native_1_*。
- `vision.csv` 取自[关闭 profiler 的独立实验](https://github.com/AkiYangDev/sglang/tree/6e1296b39614beac8128bdd16b1309d1307ff261/residual-norm)，保留 TP4、rank 0、三种单图的全部正式计时，共 84 行。每行的时间单位是毫秒。

每轮单图有 32 次融合注意力和 64 组残差更新。猫图从读取 JPEG 字节到图像向量同步完成，P50 为 19.01270 → 17.40796 ms。文中数据均为历史对照。
