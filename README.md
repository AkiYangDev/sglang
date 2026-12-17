# Ascend 910C 8 卡，DeepSeek V4.1 Flash 1017 W4A8 纯 Decode

正式请求 2048 条，并发 512，速率上限 320 请求/秒。共享 GSM8K 合成输入，种子 263，流式聊天接口，温度 0，忽略 EOS。预热 16 条各输出 1 token，另行统计。正式轮全部成功，每条输入 131072、缓存 130944、生成 1024，计时覆盖首批、持续解码和收尾。

| Mean TTFT | Mean TPOT | Mean E2E | 整机输出 tok/s | 单卡输出 tok/s |
|---:|---:|---:|---:|---:|
| 12545.6 ms | 17.1 ms | 30029.6 ms | 16076.66 | 2009.58 |

输出口径 AL 5.1308，严格草稿接受率 NOT_OBSERVED。见 terminal.log 原始结果、terminal.png 终端回放及分组缓存明细。整机 Output Token Throughput 除以 8 张物理卡。

CANN 9.2 B069.post2、ATB、torch 与 torch_npu 2.13、sgl_kernel_npu 2026.11.0.post4、AISBench 3.1.0。基于 Ascend/sglang release/20261215 的 f009ce98 加 PR #1599。TP16、DP16、EP16、动态 EPLB、CPU Engram。运行时解码图最大 25，实测通过服务管理接口将每组上限调至 19，16 路回读一致。启动脚本直接设置等效的 --pp-max-micro-batch-size 19。该冷启动写法未另行跑分，成绩来自热服务。

两个终端从解压目录运行，模型目录均按实际挂载修改。终端一启动服务，离线环境可直接指定已有源码根目录。

```bash
set -eo pipefail
git init -q sglang
git -C sglang fetch --depth=1 https://github.com/Ascend/sglang.git d8b02add6afb46355665fddacc7e4c884c8eaafc
git -C sglang checkout --detach FETCH_HEAD
export SGLANG_PATH="$PWD/sglang"
export MODEL_PATH=/weights
bash start.sh 2>&1 | tee service.log
```

等到服务日志出现 The server is fired up，在同一容器终端二运行。准备脚本只展开数据并设置模型与数据路径。数据来自 [GSM8K](https://github.com/openai/grade-school-math)，使用 [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/768058dd651130e32cda787fba187bf437637846) 生成单行样本，复测无需安装该工具。

```bash
set -eo pipefail
export MODEL_PATH=/weights
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prepare.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
curl -fsS http://127.0.0.1:30000/metrics > before.prom
ais_bench perf.py --batch-size 512 --mode perf --num-warmups 0 --debug --work-dir result 2>&1 | tee result.log
curl -fsS http://127.0.0.1:30000/metrics > after.prom
```
