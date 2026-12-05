#!/usr/bin/env bash
# Compile the two host extensions after build_deps.sh has prepared their sources.
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
deps=${1:?expected the prepared dependency directory}
sdk_bin="$ASCEND_HOME_PATH/tools/hcc/bin"

supports_format() {
    printf '#include <format>\n' | "$@" -std=c++20 -x c++ -fsyntax-only - >/dev/null 2>&1
}

(
    # The device JIT uses a different compiler and may need GCC 11 headers.
    # DeepGEMM's host extension needs a newer libstdc++ with <format>.
    if [[ -n ${CXX:-} ]]; then
        read -r -a host_command <<<"$CXX"
    else
        host_command=(c++)
    fi
    if ! supports_format "${host_command[@]}"; then
        sdk_cxx="$sdk_bin/aarch64-target-linux-gnu-g++"
        if [[ -n ${CXX:-} ]] || ! supports_format "$sdk_cxx"; then
            printf '%s\n' 'DeepGEMM needs a host C++20 compiler with <format>. Load the matching CANN Toolkit or set CC and CXX to a compatible compiler.' >&2
            exit 2
        fi
        export CC="$sdk_bin/aarch64-target-linux-gnu-gcc" CXX="$sdk_cxx"
    fi
    printf 'DeepGEMM host CXX: %s\n' "${CXX:-c++}"
    cd "$deps/deepgemm"
    DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 MAX_JOBS="${MAX_JOBS:-1}" \
        python3 setup.py build_ext --inplace
)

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
    extra_ldflags=[
        f"-L{npu / 'lib'}",
        "-ltorch_npu",
        f"-L{cann / 'lib64'}",
        "-lopapi",
        "-lascendcl",
    ],
    is_python_module=False,
)
PY

# Use a fresh interpreter, as the benchmark will, to catch loader and ABI
# errors before any worker starts or model weights are read.
PYTHONPATH="$deps/deepgemm${PYTHONPATH:+:$PYTHONPATH}" python3 - "$deps" <<'PY'
import sys
from inspect import signature
from pathlib import Path

import torch
import torch_npu  # Register the Ascend backend for the local extension.

import deep_gemm

deps = Path(sys.argv[1])
expected = deps / "deepgemm"
if not Path(deep_gemm.__file__).resolve().is_relative_to(expected.resolve()):
    raise SystemExit(f"Expected the newly built DeepGEMM under {expected}")
for name in ("shared_input", "shared_routed_post_scale"):
    if name not in signature(deep_gemm.fp8_fp4_mega_moe).parameters:
        raise SystemExit(f"DeepGEMM Python wrapper is missing {name}")
    if name not in (deep_gemm._C.fp8_fp4_mega_moe.__doc__ or ""):
        raise SystemExit(f"DeepGEMM host extension is missing {name}")
torch.ops.load_library(str(deps / "mxfp8" / "sgl_ascend_mxfp8.so"))
print("DeepGEMM shared-input ABI and MXFP8 output extension loaded.")
PY
