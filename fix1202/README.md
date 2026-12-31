# 2026-12-31 1202 Prefill 差异定位

旧对照见 [issue #115](https://github.com/AkiYangDev/sglang/issues/115) 与 ../tables/changes.csv。旧主线 907eab4d，五 PR 集成 8cf00118。此次刷新主线 b57aaa8a，集成树 cc309e2b，python/sglang 63d84178。合入顺序 542ee852、b1ed2e07、0d88ae6d、df573ba5。#63114 已包含关闭的 #63113，独立再叠会遇到 deepgemm.py add/add 冲突。refnew.patch 在原 1202 移植补丁的基础上更新了 MegaGate 入口和分发位置，保留最新的容量计算。只用于相同功能比较。测量期间 #63114 从 b1ed2e07 更新到 b4039dd3，涉及普通 softmax 和共享专家的分支判断。已检查 b4039dd3 在集成树上可以合并和应用移植补丁，未在该提交执行本轮 NPU 测试。

原始批次按请求体 SHA256 对齐。28 核 32 并发 16K/1，五项组合相对 1202 移植依次 −0.41%、−0.22%、−0.72%、−1.00%。16K/128 四批反向。两组都执行 MegaGate、DynamicMxQuant、TensorMove 和 MegaMoE，kernel.csv 为区间统计。每版只启动一次，无法用同一启动内的批次排除进程间差异。

用 wheel e6f54c1 的 template 签名识别 kLowLatency。28 核的组合 Prefill/Decode 走 LL28/LL28，1202 为 HT28/LL20。32 核两种 Prefill/Decode 都为 HT32，1202 在该设备需要 MTE 适配。1202 直写在 Gate 乘权重，组合是在 Combine 做 post scale，保留后者，不把改变数值顺序当作性能优化。

skew.py 按时间重新对齐同一设备组内不同 rank 的采集窗口，每次保留所有 40 层各自结束差小于 1 ms 的完整步。旧 Prefill 各 rank 起采错开约一步，5 步只重叠 4 步。Decode 5 步对齐，28 核首层组合与 1202 入核时间差中位数分别为 998.1 和 85.3 µs，末个 rank 进入到最后完成分别为 99.8 和 129.5 µs。32 核分别为 4022.8 和 2991.9 µs、151.8 和 160.8 µs。采集打断会影响首层耗时，不可外推至正式请求。

新同进程 A/B 用 patch.py 在容器临时解包目录加实验选择，源码树未混入实验开关。只改 Prefill 的模式，两份相互隔离的工作区共用权重，Decode 同一幅图，A=自动、B=HT。testab.py 交替 AB 和 BA，按原始种子生成，逐批 flush，检查完成长度和零命中。两组都承担双工作区的容量成本。统计输出按整批墙钟合计，置信区间为配对重采样，不能估算不同启动间的方差。输出 ID 相等率仅为诊断，非 GPQA。

## 复测结果

一次启动测一个版本，先测 1202 移植（ref54），再测全开组合（combo55）。每版 448 条正式请求全部成功。16K 为 16,384 个输入 token，1 和 128 为实际生成长度。整批同时发起，每批独立清缓存，按请求体摘要配对。16K/1 报整机输入吞吐，16K/128 报整机输出吞吐，单位 tok/s。延迟单位 ms，按移植版 → 组合版排列。

|并发|输入/输出|1202 移植|组合|变化|组合更快的批数|TTFT P50|E2E P95|
|---:|---:|---:|---:|---:|---:|---:|---:|
|16|16K/1|53,011.93|52,935.62|-0.14%|1/4|3,662.9 → 3,684.0|4,922.7 → 4,929.5|
|32|16K/1|54,219.74|53,523.78|-1.28%|0/8|6,018.4 → 6,055.7|9,697.2 → 9,827.2|
|32|16K/128|355.54|357.67|+0.60%|4/4|6,028.3 → 6,069.9|11,598.9 → 11,518.0|

32 并发 16K/1 每批平均多用 125.73 ms。前四批吞吐变化 −1.62%，后四批 −0.95%。两个版本都有随批次变慢的趋势。16K/128 平均 TPOT 从 42.57 ms 降到 41.71 ms，抵消了 TTFT 的增加。两版热身顺序、输入和分块一致，32 并发下每个 rank 每批都跑 64 次 1,024 行 Prefill。只取完整落在正式批次内的 HBM 样本，逐卡求峰值再取八卡平均，79,647.0 → 79,713.8 MB。这轮相对 1202 没有省显存。旧版相对主线的显存收益用的是另一组对照。

### 设备时间线

新采集使用 16 并发 16K/128，未纳入上表。用 interval.py 以每层中最晚结束的 MegaMoE 时间为界，排除首层，先在同一进程组内对齐各 rank。每步 39 个区间，Prefill 交集 4 步、Decode 5 步。以下为各区间的算术平均值，单位 µs。最后一个 rank 进入前已经有别的 rank 在计算。

|阶段|版本|上层结束到最后进入|最后进入到全组完成|总区间|
|---|---|---:|---:|---:|
|Prefill|1202|1825.01|1822.16|3647.17|
|Prefill|组合|2269.15|1645.13|3914.28|
|Decode|1202|201.34|96.71|298.05|
|Decode|组合|201.83|80.68|282.51|

组合 Prefill 的 156 个对齐区间中，有 103 个是 rank 5 最晚进入。单看 rank 5 自己采集的 5 步、每步第 2–40 层，从 RMSNorm 结束到 MhcPost 开始扣除同流算子后，空隙之和的中位数为 136.2 µs，1202 为 0.8 µs。DynamicMxQuant 的 HostToDevice 起点迟于上一个 Gate 结束的次数分别为 96/195 和 1/195。组合版的空隙集中在前四步，第五步基本消失。不同进程启动、采集对主机下发的干扰和请求调度均可能改变结果，不能按这个差值推算正式吞吐。

![rank 5 同流间隔和对应的逐层分布](rank5.png)

上图由 kernel_details.csv 重绘。原生 MindStudio Insight 截图均取 rank 5 第 3 步第 20 层。查看 [1202 量化](ref54/rank5/prefill-quant.png)、[组合版量化](combo55/rank5/prefill-quant.png)、[1202 专家](ref54/rank5/prefill.png) 和 [组合版专家](combo55/rank5/prefill.png)。gaps.py 可从 rank5.zip 校验并重算，结果见 rank5_gaps.csv。

### 单变量检查

1. combo53 对比自动模式与强制 HT28。32 并发 16K/1 的整机输入吞吐从 53,053.18 到 53,135.67 tok/s，8 对中 7 对更快，变化 +0.155%，配对重采样的 95% 区间为 −0.105% 到 +0.345%。16 并发 16K/1 变化 +0.626%。32 并发 16K/128 变化 −0.024%。实验额外分配 465,567,744 字节，即每卡 444 MiB。没有将该方案放进组合版。
2. ep56 是独立的 EP8 设备测试，使用简化模型配置和合成投影矩阵，调用组合版的权重打包、分发及真实专家算子。20 组 BF16 对照逐元素相等，覆盖直接写入和复制路由、两档权重、空 rank、非均匀与整批输入。固定 1,024 行，12 轮交替计时，每轮 20 次调用。rank 0 NPU Event 的单次耗时中位数分别为 752.70 µs（LL28 后乘）、751.32 µs（HT28 后乘）、751.35 µs（HT28 预乘）。第三组直接写入预乘的路由权重，计时范围不含 Gate。此用例固定专家分布，不能代表整模型。
3. 同样输入固定 DP 的两次贪心请求，32 条里组合版首 token 一致 29 条，1202 一致 30 条。组合版并发 1 的一个重复样本连同 top-3 logprobs 都一致。测试使用随机 token，不具备 GPQA 精度结论。以上没有启用确定性推理。
4. combo57 在正式组合的同一份工作区中，交替测试 Combine 后乘和 Gate 预乘，固定 LL28、32 并发。16K/1 从 53,414.89 到 53,368.22 tok/s（-0.087%），3/8 批更快，配对重采样区间 [-0.544%, +0.335%]。两组共 512 条，失败 0，命中缓存 0。输入摘要与原始对照一致。没有改回预乘。
5. combo57/cpu 沿用同一进程，切回后乘，分别对比原有调度和 CPU 亲和性按拓扑分组。16K/1 从 52,254.29 到 52,380.34 tok/s（+0.241%），4/6 批更快，配对重采样区间 [-0.101%, +0.642%]。16K/128 从 349.45 到 350.11 tok/s（+0.188%），3/4 批更快，配对重采样区间 [+0.012%, +0.364%]。平均 TPOT 从 42.51 变为 42.46 ms。两组共 640 条，失败 0，命中缓存 0。16K/1 的配对区间跨过零，且未在 1202 上复测绑核。三个单变量实验不能相加，尚未找到能稳定消除 Prefill 差距的改动。保留原默认配置。

## 按相同口径复跑

使用 8 张 28 核 Ascend 950DT，DeepSeek-V4.1-Flash-1214、CANN 9.3.0.P250、PyTorch 2.13.0、torch_npu 2.13.0.post1+dev20261216、sgl_kernel_npu 2026.11.0.post4 和 DeepGEMM-Ascend e6f54c1 nosyrk。新机的权重配置与分片索引和原来一致。该机单机 EP8 的默认 HCCL 层缺少 UBMEM，改用第 0 层。其他拓扑先核对层号。对照组和组合组必须使用同样的通信配置。初次容器设备不可见和一次 UBMEM 注册失败均发生在启动阶段，没有计时样本。

从上游 SGLang 克隆目录准备代码。EVIDENCE 指向检出本证据分支的绝对路径。准备新的目录，避开已有同名工作树和结果目录。

~~~bash
bash "$EVIDENCE/fix1202/assemble_new.sh" "$PWD/moe16-check"
export SRC_ROOT="$PWD/moe16-check"
cd "$EVIDENCE/fix1202"
umask 077
python3 -c 'import secrets;print(secrets.token_hex(32))' > .admin-key
~~~

终端一。上级的 launch.sh 保留完整参数，使用新准备的源码。先跑 ref 和 ref54，再跑 combo 和 combo55。每次结束后停止自己的服务，再开始下一组。

~~~bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
export DG_EP8_NETWORK_LAYER_INDEX=0
export SGLANG_ADMIN_API_KEY="$(cat .admin-key)"
run=ref
bash ../launch.sh "$run" 2>&1 | tee "$run.server.log"
~~~

终端二。在 fix1202 目录中等到服务可用，使用新的空结果目录，例如 runs/ref54。客户端依赖 aiohttp 和 requests，服务端与客户端需要共享结果目录。控制实验使用 /tmp/armab，每个实验使用独立容器的 /tmp。请在空白环境里执行。

~~~bash
set -eo pipefail
export SGLANG_ADMIN_API_KEY="$(cat .admin-key)"
curl -fsS http://127.0.0.1:30178/health
dir=runs/ref54
mkdir -p "$dir"
echo READY > "$dir/progress.log"
python3 ../watch.py "$dir" &
monitor=$!
trap 'touch "$dir/rc"' EXIT
python3 -u single.py "$dir" | tee "$dir/terminal.log"
touch "$dir/rc"
wait "$monitor"
grep -E 'Decode batch,.*npu graph:' ref.server.log > "$dir/selected.log"
ln -s "$PWD/ref.server.log" "$dir/server.log"
python3 shape.py "$dir"
python3 extract.py "$dir"
~~~

第二次复跑时，终端一将 run 改为 combo，终端二将结果目录改为 runs/combo55、日志名改为 combo.server.log。watch.py 在宿主机采样，需要能执行 npu-smi 并看到相同八卡及共享目录。若容器内无法读取，另开宿主机终端启动监控。完整日志仅留本机。

两个独立版本各预热 32 条，正式 448 条。两端都使用相同的单版本脚本和顺序，32 并发 16K/1 重复 8 批，16 并发 16K/1 和 32 并发 16K/128 各 4 批。终端的 single 中 A 表示本次启动的唯一版本。PASS single 后 CONTROL 是贪心的重复请求，PROFILE 是独立采集，均排除在吞吐分母之外。原始日志单独保留，终端画面由 Windows 控制台读取日志后截图。MindStudio 使用 rank 0 第 3 步第 20 个 MegaMoE 事件，采集只用来观察实际路径。

同进程诊断另用新的容器，在服务启动前把组合版 python 目录复制为 /tmp/python，运行 patch.py，随后仅对这份临时副本启动相同服务。可以将 SRC_ROOT 指向一个全新的目录并把其中 combo 符号链接指向 /tmp，使 launch.sh 使用临时副本。服务和客户端在同一容器内运行，使用 runs/combo53 和 testab.py，诊断副本只适用于本文 28 核 EP8、1024 行、无投机场景。控制文件在两批之间更改，不能在共享服务上运行。正式测量 896 条，两个模式各 448 条。不要把双工作区实验当作发布版。

重算时在本目录执行下列命令。shape.py 依赖保存在本机的完整服务日志，公开数据为各 rank 的 shape.csv 摘要。旧版对照在上一级目录。

~~~bash
python3 verify_measure.py ref54 combo55 combo53
python3 analyze.py combo53
python3 vs.py combo55
python3 table.py
python3 trend.py
for d in combo53 ref54 combo55; do python3 kernels_ab.py "$d"; done
python3 lane.py ref54 combo55
python3 control_stats.py combo55 ref54
python3 control_stats.py combo53
python3 kernel.py
python3 skew.py
python3 interval.py
python3 gaps.py
python3 plot.py  # 需 matplotlib
~~~

### 复跑补充实验

在单独的空容器中复现 ep56。先加载与服务相同的 CANN 和 Python 依赖，停止本容器内先前的测试服务，确保 8 卡空闲，确认 /tmp/python 不存在。下面的工作目录为证据库的 fix1202。

~~~bash
test ! -e /tmp/python
cp -a "$SRC_ROOT/combo/python" /tmp/python
export PYTHONPATH="/tmp/python:${PYTHONPATH:-}"
export DG_EP8_NETWORK_LAYER_INDEX=0 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=2 TORCH_USE_RTLD_GLOBAL=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
torchrun --standalone --nproc-per-node=8 ep.py
~~~

combo57 只在另一份全新、独立的组合版临时副本中运行 scale_patch.py。和 combo53 一样，服务与客户端共享 /tmp，只在本机隔离容器下操作。以下命令要求 npu-smi info -t topo 显示卡 0–3 对应 CPU 288–383，卡 4–7 对应 CPU 96–191，容器可用 CPU 0–383。affinity.py 按该机器的实际拓扑为每个调度进程划分 24 个 CPU，只在完成缩放实验后、两批间修改本次容器日志记录的调度线程。其他机器应先调整 cpus() 和可用 CPU 集合，不要照搬。没有改变内存放置策略。

~~~bash
# 终端一，沿用前文 MODEL_PATH、SRC_ROOT、网络层、管理密钥
npu-smi info -t topo
test ! -e /tmp/python
cp -a "$SRC_ROOT/combo/python" /tmp/python
python3 scale_patch.py
mkdir -p runs/combo57 runs/scale-server
ln -s /tmp "$PWD/runs/scale-server/combo"
SRC_ROOT="$PWD/runs/scale-server" bash ../launch.sh combo 2>&1 | tee runs/combo57/server.log
~~~

~~~bash
# 终端二，在同一个容器、相同的 fix1202 目录
export SGLANG_ADMIN_API_KEY="$(cat .admin-key)"
curl -fsS http://127.0.0.1:30178/health
python3 -u scale_test.py runs/combo57 | tee runs/combo57/terminal.log
python3 shape.py runs/combo57
~~~

scale_test.py 复用 32 并发的原始请求种子。先执行改变 1,024 行 Prefill 缩放位置的实验，两个模式各热身 32 条，再各跑 8 批 16K/1。随后回到后乘，两个模式复用同一服务，测试调度亲和性。两项都交替使用 AB 和 BA，切换只发生在两批之间。16K/1 和 16K/128 使用独立的请求体摘要。前者有 6 对，后者有 4 对。脚本最后恢复调度进程的 CPU 亲和性。shape.csv 覆盖预热和缩放实验。下载本文数据后在 fix1202 下运行 python3 extra.py 可重算两项对照。
