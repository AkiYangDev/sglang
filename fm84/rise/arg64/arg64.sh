set -eu
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=32
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64
umask 077
exec >"/out/$TAG.log" 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/tmp:/work/python:${PYTHONPATH:-}
cat >sitecustomize.py <<'PY'
import ctypes, os, torch
ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), 'lib/libtorch_python.so'),mode=ctypes.RTLD_GLOBAL)
PY
cp -a /usr/local/python3.12.16/lib/python3.12/site-packages/sgl_kernel_npu /tmp/
tar xzf /work/ops.tgz --strip-components=2
cp /work/one_row.py /tmp/sgl_kernel_npu/implementation/triton/sample/row_argmax.py
export SGLANG_NPU_VIT_FUSION=1 SGLANG_NPU_VIT_GRAPH_CAPACITY=0
head -c 32 /dev/urandom|base64 >/out/admin
export SGLANG_ADMIN_API_KEY=$(cat /out/admin)
grep -hE "^(version|innerversion)=" "$ASCEND_HOME_PATH"/aarch64-linux/ascend_toolkit_install.info
export SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1
exec timeout -k 45s 5400s python3 -Bu -m sglang.launch_server --model-path /weights --served-model-name dsv41-1214 --device npu --tp-size 4 --ep-size 4 \
 --engram-config '{"placement":"cpu","replication":"per_node","pool":{"offload_scales":true}}' --attention-backend dsv4 --swa-prefix-tails 0 --page-size 128 --enable-multimodal --mm-preprocess-cache-size-mb 0 --image-processor-backend auto --mm-attention-backend ascend_attn \
 --moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}' \
 --attn-dp-size 1 --context-length 8192 --chunked-prefill-size 1024 --max-running-requests 64 --enable-cache-report \
 --mem-fraction-static 0.99 --max-total-tokens 335872 --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full --cuda-graph-bs-decode 64 \
 --host 127.0.0.1 --port 30361 --dist-init-addr 127.0.0.1:5631
