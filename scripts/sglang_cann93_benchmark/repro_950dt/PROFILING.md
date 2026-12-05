# 采集 950DT Prefill Profiling

从 [复现说明](README.md) 克隆到的 `sglang-950dt-repro` 仓库根目录执行。沿用同一个 CANN 环境、依赖目录、模型路径和本机绑核。首次采集建议选 **8K、八个 rank、两步**。脚本沿用原生 benchmark 的采集窗口和导出逻辑。 [采集入口 run.sh](run.sh)

## 1. 预检，再采集 8K

```bash
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --check --profile 8192
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --profile 8192
```

第一条打印实际原生命令，核对依赖和编译环境，不启动八卡 Worker。检查是否出现 `[bisheng preflight] OK`，以及原生命令里的 `--bench-profile-steps 2` 和 `--bench-profile-ranks all`。第二条加载模型，在实际的 128K 输入、124K 真实缓存和 4K 新算负载上开始采集。

默认采集 CPU 和 NPU 时间线，级别为 Level1，关闭 Python 堆栈、输入 shape 和内存采集。8K 按满步发射计数，跳过前 31 个满步，采第 32、33 个满步。正式吞吐的计分窗口是热身五步后的十个满步，时间线用于分析算子与通信，性能对比请用关闭 profiler 的正式跑分。

### 需要少采几张卡或看显存时

```bash
# 只保存 DP0 与 DP3 的 trace。其余 rank 继续正常参加八卡运行。
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --profile --profile-ranks 0,3 8192

# 怀疑分配与回收导致卡顿时，另开一轮采集内存。
bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --profile-memory 8192
```

选项写在 chunk 数字之前。每轮采一个档位，可把 `8192` 换成 `2048`、`4096`、`16384` 或 `32768`。比较 EP rank 间的等待和通信时用默认八卡采集。只看少数 rank 的局部算子时，可以缩小 trace 范围。

32K 采集自动使用 **160 条请求/rank**。固定每条请求新算 4K 时，128 条只够 16 个满步。要在十步正式计分之后再采两步，还需给最后的排空留出余量。其余档采集仍使用 128 条/rank。

## 2. 去哪里找文件，怎么确认真的采到

终端开头打印 `Results: .../profile.XXXXXX`。把冒号后的实际路径填给 `RESULT_DIR`。8K 文件都在它下面的 `8192/`。采集轮用下面的 `.done` 和导出文件核对。README 中的 `verify_point.py` 用于关闭 Profiling 的正式跑分目录 `run.XXXXXX`。

```bash
# 替换成终端显示的实际 Results 路径。
export RESULT_DIR=/path/to/profile.XXXXXX
point="$RESULT_DIR/8192"
cat "$point/exit"
find "$point/raw" -maxdepth 1 -name 'profile-dp*.done' -print -exec cat {} \;
find "$point/raw/profile" -type f \( -name 'trace_view.json' -o -name 'kernel_details.csv' -o -name 'operator_memory.csv' -o -name 'memory_record.csv' \) -print
```

| 路径 | 怎么用 |
| --- | --- |
| `exit` | 看启动命令是否成功退出。成功为 `0` |
| `raw/profile-dpN.done` | rank N 采集结束的标记，内容是采到的步数，默认应为 `2`。默认八卡应各有一份 |
| `raw/profile/dpN/.../ASCEND_PROFILER_OUTPUT/trace_view.json` | rank N 的时间线，适合看 Host 发射、NPU 执行和通信是否重叠 |
| `raw/profile/dpN/.../ASCEND_PROFILER_OUTPUT/kernel_details.csv` | 算子/任务明细，按时间段或算子聚合时使用 |
| `operator_memory.csv`、`memory_record.csv` | 同一输出树中的内存记录，采集时加 `--profile-memory` |
| `terminal.log`、`command.sh` | 看采集开始日志、导出警告，以及完整启动参数 |

采集开始时可以在 `terminal.log` 搜索 `start capture`。采集和离线导出分两段完成，等整个命令退出再查解析文件。若有 `.done` 而找不到 `trace_view.json`，先查 `terminal.log` 里的 `[Profile] WARNING`，保留 `raw/profile` 的原始文件以便离线解析。若连 `.done` 都缺，再看是否有 rank 提前退出或中途失去了满步。

需要重新解析 DP0 时，在相同的 Torch/CANN 环境执行下面的命令。其他 rank 换成对应的 `dpN` 目录。

```bash
python3 - "$point/raw/profile/dp0" <<'PY'
import sys
from torch_npu.profiler.profiler import analyse

analyse(sys.argv[1], max_process_number=1)
PY
```

需要分享给排查同事时，在同一个 shell 中打包整档原始证据。

```bash
tar -czf "$RESULT_DIR/profile-8192.tgz" -C "$point" command.sh terminal.log result.jsonl raw
```
