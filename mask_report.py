from pathlib import Path
import csv, json, collections, sys, statistics, re

names = sys.argv[1:]
rows = []
for tag in names:
    stats = json.loads(Path(tag, f"{tag}-stats.json").read_text())
    for stage, devices in stats.items():
        for rank, v in devices.items():
            c = collections.Counter()
            for repeats, ops in v["sequence"]:
                for op in ops:
                    if "mega_gate" in op:
                        op = "MegaGate"
                    if "mega_moe" in op or op == "MegaMoe":
                        op = "MegaMoE"
                    c[op] += repeats
            assert c["MegaMoE"] == len(v["spans"])
            rows.append(
                dict(
                    run=tag,
                    phase=stage,
                    rank=rank,
                    **{
                        k: c[k]
                        for k in [
                            "MegaMoE",
                            "MegaGate",
                            "MatMulV3",
                            "MoeGatingTopK",
                            "Range",
                            "Less",
                            "Cast",
                            "SelectV2",
                            "QuantBatchMatmulV3",
                            "DynamicMxQuant",
                            "TensorMove",
                            "ClippedSwiglu",
                            "Axpy",
                        ]
                    },
                )
            )
with open("public/moe-operations.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
text = [
    "### 用任务序列检查执行路径",
    "下表统计每张卡 10 步 Decode 的 400 个 MoE 区间。八卡计数若有差异则显示最小值和最大值。统计只覆盖同一条流，其他流及区间外任务不计入。[每卡明细](RAW/moe-operations.csv)",
    "| 版本 | MegaGate | Range | Less | Cast | QuantBatchMatmulV3 | Axpy | MegaMoE |\n|---|---:|---:|---:|---:|---:|---:|---:|",
]
for tag in names:

    def count(op):
        nums = [r[op] for r in rows if r["run"] == tag and r["phase"] == "decode"]
        return str(min(nums)) if min(nums) == max(nums) else f"{min(nums)}–{max(nums)}"

    text[-1] += (
        "\n| "
        + tag
        + " | "
        + " | ".join(
            count(k)
            for k in [
                "MegaGate",
                "Range",
                "Less",
                "Cast",
                "QuantBatchMatmulV3",
                "Axpy",
                "MegaMoE",
            ]
        )
        + " |"
    )
text.append(
    "主线的共享专家路径包含两次 QuantBatchMatmulV3，中间有激活函数，最后通过 Axpy 合并。只开 MegaGate 时仍保留这些任务。DeepGEMM 通过共享权重参数把这部分计算纳入 MegaMoE。区间内的独立任务消失了，共享专家仍参与计算。"
)
text.append(
    "Range 与 Less 可用于核对有效行掩码是否在跨层复用。1202 的模型入口负责建立[前向作用域](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/models/deepseek_v4.py#L5756-L5773)，社区实现使用[AscendOps 的掩码缓存](https://github.com/sgl-project/sglang/blob/88094dcc00a44f9d5bc9d1def0d81ec0203920e4/python/sglang/srt/hardware_backend/npu/moe/topk.py#L50-L72)。另一个差别是 1202 直写路由缓冲时会提前乘路由系数，组合版根据模型设置在专家合并时处理缩放。两者的舍入位置可能不同。"
)
Path("mask.md").write_text("\n\n".join(text))
print(text[2])
