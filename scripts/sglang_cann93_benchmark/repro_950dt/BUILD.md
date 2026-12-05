# 编译 950DT Prefill 复现依赖

在目标机器的 **Linux aarch64 推理容器**里操作。先按 [复现说明](README.md#1-准备环境) 克隆仓库并进入 `sglang-950dt-repro`。本文的脚本路径都从这个仓库根目录算起，编译入口是 [`scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh`](build_deps.sh)。编译只需要 CPU、CANN Toolkit 和 Python 开发环境。模型权重、8 张空闲卡和绑核配置留给后面的 benchmark。

## 常规编译

容器已有匹配的 CANN Toolkit、Torch/torch-npu 和 Ascend Python 包时，[加载 CANN 环境后](README.md#1-准备环境)，在仓库根目录运行这一条。

```bash
bash scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh
```

看到 `DeepGEMM shared-input ABI and MXFP8 output extension loaded.`，就可以[设置权重和绑核](README.md#设置权重和绑核)。编译和跑分默认使用同一个仓库内依赖目录。只更新文档或启动命令、且仍在原来的 Python、Torch、torch-npu 和 CANN 环境时，可以用原编译产物直接做预检。换了容器或这些组件的版本时，在新环境重新执行编译。只有需要改编译器、换存储目录或容器无法联网时，才展开下面对应的说明。

本次在原 CANN 容器用固定的公开源码，从无构建产物的目录完成两份宿主扩展编译和动态加载，并用新产物通过 8K 启动预检。目标机器的八卡正式结果取决于目标环境。

## 参考环境与编译细节

<details>
<summary>核对 CANN、Torch 和其他依赖版本</summary>

建议使用已有的 CANN 9.3 推理镜像，并在之后跑 benchmark 的同一个 Python 环境编译。原机版本如下。Ascend 软件包用所在环境提供的 wheel，优先匹配这个组合。

| 类型 | 原机版本或要求 |
| --- | --- |
| CANN Toolkit 和 NNAL/ATB | CANN `9.3.0-beta.1`，ATB 与容器和驱动版本配套。需要 Toolkit 的 `include`、`lib64` 和 `bin/bisheng` |
| Python 和 Torch | CPython 3.12.15，`torch 2.13.0+cpu`，`torch-npu 2.13.0` |
| Ascend Python 包 | `sgl-kernel-npu 2026.11.0.post4`、`cannbot-dsl 0.8.0` 和 `cann_shmem 1.7.0`。需要能导入对应模块，模型运行还依赖推理镜像已有的 Python 组件 |
| 构建工具 | Git、GNU patch、Ninja、setuptools、当前 Python 的开发头文件 |
| DeepGEMM 宿主编译器 | 支持 `<format>` 的 C++20 工具链。原机用 CANN 随附的 GCC 14.3，系统默认 GCC 11 在此处无法编译 |
| DeepGEMM 设备 JIT | CANN Bisheng，原机给它的是系统 GCC 11 标准库头文件。Bisheng 和宿主编译器的头文件设置各自独立 |

用对应版本的 Toolkit 进入环境。可以改 `CANN_ENV` 和 `ATB_ENV`，以容器中实际安装的路径为准。

```bash
export CANN_ENV=/usr/local/Ascend/ascend-toolkit/latest/set_env.sh
export ATB_ENV=/usr/local/Ascend/nnal/atb/set_env.sh
source "$CANN_ENV"
if [ -r "$ATB_ENV" ]; then
  source "$ATB_ENV"
fi

printf 'Toolkit: %s\n' "$ASCEND_HOME_PATH"
uname -m
python3 --version
command -v git patch ninja c++ python3
test -r "$ASCEND_HOME_PATH/include/acl/acl.h"
test -x "$ASCEND_HOME_PATH/bin/bisheng"
python3 - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

for name in ("torch", "torch-npu", "sgl-kernel-npu", "cannbot-dsl", "cann-shmem"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "no distribution metadata")

for name in ("torch", "torch_npu", "sgl_kernel_npu"):
    spec = find_spec(name)
    if spec is None:
        raise SystemExit(f"Missing required Python package: {name}")
    print(name, spec.origin)
PY
```

环境有时通过 `PYTHONPATH` 引入平台提供的依赖，模块能找到但没有安装元数据。请按镜像或 wheel 清单核对实际版本。

</details>

<details>
<summary>脚本具体做什么、怎样保存日志和手动指定编译器</summary>

在仓库根目录和同一个已加载 CANN 的 shell 执行。依赖和编译产物建议放持久盘，编译与跑分都使用同一个 `REPRO_DEPS`。

```bash
export REPRO_DEPS="$PWD/.repro-950dt/deps"
export REPRO_WORK_DIR="$PWD/.repro-950dt/runs"
export MAX_JOBS=1
mkdir -p "$REPRO_WORK_DIR"
set -o pipefail
bash scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh 2>&1 | tee "$REPRO_WORK_DIR/build.log"
```

构建脚本依次执行下面几步。

1. **准备 QLI。** 找到当前 Python 使用的 `sgl_kernel_npu`，给独立覆盖目录写入修复后的 selector。支持已知原始文件和字节完全相同的已修复文件，按 SHA-256 核对。其余文件仍从原安装包读取。
2. **拉取 DeepGEMM。** 拉取公开仓库的固定提交，初始化构建用的 DeepJIT 和 magic_enum 子模块，应用本分支的供应商补丁及 DeepJIT 头文件。构建机器需要能访问这些 Git 仓库。 [DeepGEMM-Ascend 固定基线](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
3. **编译 DeepGEMM 宿主扩展。** 先检查 `CXX`（未设置时检查系统 `c++`）是否能包含 `<format>`。系统编译器不满足时，脚本会尝试当前 Toolkit 的宿主 GCC。需要手工指定时，用配套的 `CC` 和 `CXX`，例如下文的 Toolkit 编译器命令。
4. **编译 MXFP8 输出扩展。** 用当前 Python 环境的 Torch 扩展构建接口，链接当前 Toolkit 和 torch-npu。最后在新解释器中加载两份库，检查 DeepGEMM 的 `shared_input` 和 `shared_routed_post_scale` 接口。

手工指定 Toolkit 宿主编译器时，可执行以下完整命令。请先确认两个可执行文件存在。

```bash
host_bin="$ASCEND_HOME_PATH/tools/hcc/bin"
test -x "$host_bin/aarch64-target-linux-gnu-gcc"
test -x "$host_bin/aarch64-target-linux-gnu-g++"
CC="$host_bin/aarch64-target-linux-gnu-gcc" \
CXX="$host_bin/aarch64-target-linux-gnu-g++" \
bash scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh 2>&1 | tee "$REPRO_WORK_DIR/build.log"
```

</details>

<details>
<summary>检查编译出来的动态库和 QLI 指纹</summary>

```bash
export REPRO_DEPS="${REPRO_DEPS:-$PWD/scripts/sglang_cann93_benchmark/.work-cann930/repro-deps}"
```

下面的命令可用于检查实际产物。自定义过 `REPRO_DEPS` 时沿用原值。

```bash
find "$REPRO_DEPS/deepgemm/deep_gemm" -maxdepth 1 -name '_C*.so' -print
ls -l "$REPRO_DEPS/mxfp8/sgl_ascend_mxfp8.so"
sha256sum "$REPRO_DEPS/qli/sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py"
```

QLI 的 SHA-256 应为 `264c853de8c2a933abc4da5fbd2240165343a04cb0f881cbe034df63b35e97cb`。库加载成功后，[按 README 设置模型路径和本机绑核](README.md#1-准备环境)，再从仓库根目录执行 `bash scripts/sglang_cann93_benchmark/repro_950dt/run.sh --check 8192`。这一步由 Bisheng 验证设备编译所需的头文件并打印原生启动参数，正式 8K 才会占用八卡。

</details>

## 内网容器怎么带入源码

<details>
<summary>容器无法访问 GitHub 时，按这里准备离线源码</summary>

能联网的机器先打包公开源码。Git checkout 与编译机器的 CPU 架构无关，实际编译在目标容器完成。

```bash
vendor_pack=$(mktemp -d)
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git "$vendor_pack/deepgemm"
git -C "$vendor_pack/deepgemm" checkout --detach fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git -C "$vendor_pack/deepgemm" submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
git -C "$vendor_pack/deepgemm" submodule status -- third-party/deep-jit third-party/magic_enum
tar -czf "$PWD/deepgemm-950dt-source.tgz" -C "$vendor_pack" deepgemm
```

把 `deepgemm-950dt-source.tgz` 传到目标容器。在**新建的依赖目录**解包，保留 Git 元数据，再跑同一个构建脚本。

```bash
export REPRO_DEPS="$PWD/.repro-950dt/deps"
export REPRO_WORK_DIR="$PWD/.repro-950dt/runs"
mkdir -p "$REPRO_DEPS" "$REPRO_WORK_DIR"
test ! -e "$REPRO_DEPS/deepgemm" &&
  tar -xzf /path/to/deepgemm-950dt-source.tgz -C "$REPRO_DEPS" &&
  bash scripts/sglang_cann93_benchmark/repro_950dt/build_deps.sh
```

</details>

## 编译卡住时从哪里查

| 现象 | 检查方法 |
| --- | --- |
| 拉取 DeepGEMM 或子模块失败 | 检查目标容器到公开 GitHub 的连接，或用上面的源码包完成离线准备 |
| 找不到 `<format>` | 查看 `build.log` 的 `DeepGEMM host CXX`，确认选中的宿主编译器支持该头文件 |
| 找不到 `libtorch_npu.so`、`libopapi.so` 或 `GLIBCXX_*` | 用 `ldd` 查看两份 `.so` 的实际链接目标，检查容器的 Torch、CANN 库路径和宿主编译器运行库是否匹配 |
| QLI SHA 校验失败 | 看上面打印的 `sgl_kernel_npu` 实际位置，切回与参考版本匹配的安装包后重跑构建 |
| 动态库已加载，Bisheng 仍在 `--check` 报错 | 检查 `ASCEND_HOME_PATH` 是否指向实际 Toolkit，再核对 `/usr/include/c++/11` 和 `/usr/include/aarch64-linux-gnu/c++/11`。头文件装在别处时，用 `BENCH_BISHENG_CCC_OVERRIDE` 指定实际路径 |
