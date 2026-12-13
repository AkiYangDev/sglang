# 首次并发爬升与热机复测

同一台 Ascend 910C 八卡机，CANN 9.2.0 B064，原生 AISBench 3.1.0。服务端和客户端依赖、完整源码及输入文件生成方式见 [宽度 20 复测包](https://github.com/AkiYangDev/sglang/tree/8c5efde4e8e38e98e55d427ed90c957e507b07ac/pr1580-5966d77e)。这份目录增加了宽度 22 的对照和编译缓存记录。

## 复算

```bash
sha256sum -c SHA256SUMS
python3 verify-results.py
python3 timeline.py
```

以上按每轮全部 1024 条请求计算。timeline.py 从首条发出开始，按客户端首 token 到达时间、请求完成时间分别排序，给出第 256 条的两个时间点和剩余用时，单位为秒。

每份 *-jit.csv 都来自服务端 SGLang 缓存目录。同一路径下每份 .source 和 .npubin 文件按内核名和所在目录配对，两个时间列均为相对于该轮观察起点的毫秒数。观察从第一条请求抵达服务端前几秒开始，到本轮结束后几秒为止。编译产物数量可能包含并行进程产生的副本。coverage 是全部文件时间区间的并集长度，只用于判断编译活动是否与爬升重合。这个时间不能从全场成绩中扣除。

## 复测

分别启动两次服务。两次用相同的源码和测试输入，每次都在安装好依赖、挂载好权重的空白 /a3 目录解压本测试包，在服务端依次执行下面两条命令。先测宽度 20，结束后再将启动脚本换成 start-wide22.sh 测宽度 22。

```bash
bash setup-source.sh
bash start-verify20.sh
```

每次服务就绪后都在客户端运行以下两条命令。

```bash
python3 prepare.py
python3 warm.py
```

宽度 20 的客户端顺序如下。

```bash
for run in verify20 repeat20 confirm20; do
  python3 check_output.py && ais_bench z1024.py --mode perf --num-warmups 0 --work-dir "$run" || exit 1
done
```

宽度 22 的客户端顺序如下。

```bash
for run in wide22 repeat22; do
  python3 check_output.py && ais_bench z1024.py --mode perf --num-warmups 0 --work-dir "$run" || exit 1
done
```

每种配置测首轮和热机轮时都保持同一个服务进程。若已有对应编译缓存，首次执行也可能直接复用。宽度 22 还改变了补批间隔、分发容量、通信缓冲和缓存池大小，不能将两组吞吐差异全部归因于验证宽度。保留原始终端图片、日志、计数器以及全部客户端记录。
