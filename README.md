## 128K 纯 Prefill · 索引算子实验与独立样本复测

**单卡最高 4074.56 tok/s，平均 TTFT 7.55 秒。** 换成未参与调参的 16 条输入，并发 4 时单卡 4058.61 tok/s，平均 TTFT 14.64 秒。单卡超过 10000 tok/s 的目标仍未达成。

这组测试使用了额外的 Page8 算子和 CP 适配代码。**只用 release/20261215 原版代码的配置和命令见下一节**，可直接用公开复测包。两组使用 Ascend 910C 单机 8 卡、CANN 9.2 B069.post2、DeepSeek-V4.1-Flash-1017 W4A8，均基于 [f009ce98](https://github.com/Ascend/sglang/commit/f009ce98cb55440a35375756a4e05fc311159e90)。

| 配置 | 并发 / 请求 | 设定请求/秒 | 实测 QPS | Mean TTFT (ms) | Mean E2E (ms) | 整机输入 (tok/s) | 单卡输入 (tok/s/卡) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Page8 实验组 | 2 / 8 | 0 | 0.2487 | 7549.0 | 7549.5 | 32596.48 | **4074.56** |
| Page8 实验组 | 4 / 16 | 0 | 0.2477 | 14640.3 | 14640.8 | 32468.85 | **4058.61** |
| 原版 MegaMoE | 4 / 16 | 0 | 0.2152 | 16852.9 | 16853.2 | 28205.67 | **3525.71** |
| Page8 实验组 | 4 / 16 | 0.2 | 0.1949 | 8326.3 | 8326.7 | 25542.63 | **3192.83** |

上表各轮全部成功，0 失败。输入 131072、输出 1，关闭前缀缓存，逐批复核每条实际预填充 65536 + 65536、命中 0。单 token 输出没有 TPOT。使用 AISBench 全程 Input Token Throughput 除以 8。两组均为 MegaMoE，未开 EPLB，未指定静态专家布局。

[原版服务启动脚本](start.sh) · [实验启动参数](start-page.sh)

#### 并发 2，8 条请求

[原始终端输出](p8/terminal.log) · [AISBench CSV](p8/p8.stats.csv) · [时间戳](p8/p8.rows.csv) · [服务端分块](p8/prefill.csv)

![p8 终端截图](p8/terminal.png)

### 为什么测 Page8

单开 MegaMoE 后，设备时间线中 SparseLightningIndexer 仍占约 906 ms。Page8 把候选块映射为每页 8 个 token 的页表，保留每个查询可见的历史范围。发现分数并列时，相关行交回原算子处理。相比同样 8 条输入的原版 MegaMoE，单卡吞吐提高 15.32%。在并发 4、同样 16 条输入上，实测变化为 +15.11%。

**首 token 核对**　按输入哈希配对。并发 2 的 8 条和并发 4 的另 16 条，两组输入没有重叠。Page8 与相同分块、相同 MegaMoE 的原版逐条比较，分别为 8/8 和 16/16 一致。并发 4 限速前后也为 16/16 一致。更早的三段分块 AllToAllV 与两种 MegaMoE 都有相同的 2 条差异，不能归因于 Page8。预热时额外对比了 16 个设备各 8 次索引输出，每次 4096 行 × 512 项，差异为 0。这些检查仅覆盖当前样本和首 token，未验证长输出或完整模型精度。

### 复测并发 4 的两轮

公开包含客户端、终端结果和启动参数。复测原版时，在上面链接的包目录中运行 `start.sh`，环境和源码路径设置见下节。实验组还需要单独部署兼容的 `aclnnLightningIndexerV2Page8`、同分处理和 CP 适配。公开包不含这套额外依赖，单独运行 `start-page.sh` 无法复现该组。

以下命令按实验组的执行顺序排列。使用原版对照时，预热后仅执行并发 4 的不限速轮，工作目录用 `m4`。在其他机器上按当地不限速 QPS 向下截到一位小数，调整最后一行的请求速率。

```bash
set -eo pipefail
export MODEL_PATH=/weights OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 prep_p.py
python3 prepare_c2.py
python3 prepare_c4.py
ais_bench warm.py --mode perf --num-warmups 0 --debug --work-dir warmup
ais_bench c2.py --mode perf --batch-size 2 --request-rate 0 --num-warmups 0 --debug --work-dir p8
ais_bench c4.py --mode perf --batch-size 4 --request-rate 0 --num-warmups 0 --debug --work-dir p8c4
ais_bench c4.py --mode perf --batch-size 4 --request-rate 0.2 --num-warmups 0 --debug --work-dir p8rr
```

<details>
<summary>并发 4 三轮原始终端截图</summary>

#### 实验组，不限速

[原始终端输出](p8c4/terminal.log) · [AISBench CSV](p8c4/p8c4.stats.csv) · [时间戳](p8c4/p8c4.rows.csv) · [服务端分块](p8c4/prefill.csv)

![p8c4 终端截图](p8c4/terminal.png)

#### 原版 MegaMoE，不限速

[原始终端输出](m4/terminal.log) · [AISBench CSV](m4/m4.stats.csv) · [时间戳](m4/m4.rows.csv) · [服务端分块](m4/prefill.csv)

![m4 终端截图](m4/terminal.png)

#### 实验组，0.2 请求/秒

[原始终端输出](p8rr/terminal.log) · [AISBench CSV](p8rr/p8rr.stats.csv) · [时间戳](p8rr/p8rr.rows.csv) · [服务端分块](p8rr/prefill.csv)

![p8rr 终端截图](p8rr/terminal.png)

</details>
