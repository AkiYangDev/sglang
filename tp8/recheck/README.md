# 设备配置读取变更后的复核

SGLang [19f2e8b](https://github.com/sgl-project/sglang/commit/19f2e8bffbfeb39c14e8b1029cb619268281b2d3) 将处理器中判断 NPU 的设备来源从 ServerArgs 改为运行时上下文。按上一级的设置补跑一次 `bench pr sg19`，与首次测量分开。对全部 8 个 rank、10 个场景比较，末次输出与各自的本地参考及之前提交的哈希均相同。可在此目录复查。

```python
import json
from pathlib import Path

for i in range(8):
    old = json.loads(Path(f"../results/sg8-{i}.json").read_text())
    new = json.loads(Path(f"sg19-{i}.json").read_text())
    assert new.keys() == old.keys()
    for case, row in new.items():
        assert row["sha"] == row["ref"] == old[case]["sha"]
        assert row["diff"] == 0 and len(row["raw"]) == 20
```

## PNG 元数据检测变更

随后发布的 [98dcd6e](https://github.com/sgl-project/sglang/commit/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a) 调整 PNG 方向元数据检测。用同一台设备补跑 `bench pr sg98`，上方复查代码把 sg19 替换为 sg98 即可使用。10 项 × 8 卡的末次输出仍与本地参考和之前提交一致，包括 574×424 和 2400×1700 两种 RGB PNG。这一轮 rank 0 计时各 20 次，P50 分别为 18.04 和 63.70 ms。作为单轮功能回归记录，未并入双轮对比。

[处理器代码](https://github.com/sgl-project/sglang/blob/98dcd6e0dd2e2a1edbb5d572e87053ff45ddab5a/python/sglang/srt/hardware_backend/npu/dsv4/vision_preprocess.py#L112-L157)对普通 RGB 静态 PNG 可使用 Rust 解码。带透明度、方向元数据、动画及非 RGB 输入交回共享加载流程。这里只对普通 RGB PNG 做了设备复测。整模测试中，颜色顺序题在线生成 384×384 RGB PNG 并通过 data:image/png 传入，照片性能组使用 JPEG。
