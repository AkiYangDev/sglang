#!/usr/bin/env bash
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${ASCEND_HOME_PATH:?source the CANN 9.3 set_env.sh first}"
deps=$(realpath -m "${REPRO_DEPS:-$here/../.work-cann930/repro-deps}")
mkdir -p "$deps"
deepgemm="$deps/deepgemm"
base=fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
if [[ ! -e $deepgemm ]]; then
    git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git "$deepgemm"
    git -C "$deepgemm" checkout --detach "$base"
fi
test "$(git -C "$deepgemm" rev-parse HEAD)" = "$base"
git -C "$deepgemm" submodule update --init --recursive
if git -C "$deepgemm" apply --check "$here/deepgemm-runtime.patch"; then
    git -C "$deepgemm" apply "$here/deepgemm-runtime.patch"
else
    git -C "$deepgemm" apply --reverse --check "$here/deepgemm-runtime.patch"
fi
cp "$here/deepjit-exception.hpp" "$deepgemm/third-party/deep-jit/include/deep_jit/utils/exception.hpp"
(
    cd "$deepgemm"
    DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 MAX_JOBS="${MAX_JOBS:-1}" \
        python3 setup.py build_ext --inplace
)

installed=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('sgl_kernel_npu').origin).resolve().parent)")
mkdir -p "$deps/qli"
if [[ ! -e $deps/qli/sgl_kernel_npu ]]; then
    cp -as "$installed" "$deps/qli/sgl_kernel_npu"
fi
selector=implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
active="$deps/qli/sgl_kernel_npu/$selector"
original="$installed/$selector"
expected=264c853de8c2a933abc4da5fbd2240165343a04cb0f881cbe034df63b35e97cb
if ! printf '%s  %s\n' "$expected" "$active" | sha256sum --check --status; then
    printf '%s  %s\n' 9f521cb2671de55306c9dba29676f40bf268c44c663617f9152697715ea098c7 "$original" |
        sha256sum --check
    stage=$(mktemp "$deps/qli/indexer.XXXXXX")
    patch --batch --forward --output="$stage" "$original" "$here/qli-dma-seed.patch"
    printf '%s  %s\n' "$expected" "$stage" | sha256sum --check
    mv -f "$stage" "$active"
fi

mkdir -p "$deps/mxfp8"
python3 - "$here/mxfp8_matmul_out.cpp" "$deps/mxfp8" <<'PY'
import os
import sys
from pathlib import Path

import torch_npu
from torch.utils.cpp_extension import load

source, build = sys.argv[1:]
cann = Path(os.environ["ASCEND_HOME_PATH"])
npu = Path(torch_npu.__file__).resolve().parent
load(
    name="sgl_ascend_mxfp8",
    sources=[source],
    build_directory=build,
    extra_cflags=["-O2", "-std=c++20"],
    extra_include_paths=[str(cann / "include"), str(npu / "include")],
    extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu", f"-L{cann / 'lib64'}",
                   "-lopapi", "-lascendcl"],
    is_python_module=False,
)
PY
