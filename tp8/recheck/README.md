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
