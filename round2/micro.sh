set -eu
umask 077

export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/tmp:/work/python:${PYTHONPATH:-}
cat >sitecustomize.py <<'PY'
import ctypes, os, torch
ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), 'lib/libtorch_python.so'),mode=ctypes.RTLD_GLOBAL)
PY
cp -a /usr/local/python3.12.16/lib/python3.12/site-packages/sgl_kernel_npu /tmp/
tar xzf /work/ops.tgz --strip-components=2
export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=4
mode=${TAG%-*}
if [[ "$mode" == packed && "$TAG" == packed-3 ]]; then
    (cd /work && python3 -u /work/tensors.py npu)
fi
exec python3 -u /work/gather_test.py "$mode"
