set -eo pipefail

: "${SGLANG_REPO:?SGLang checkout directory}" "${MODEL_PATH:?model directory}"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export PYTHONPATH=$SGLANG_REPO/python:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 XDG_CACHE_HOME=$PWD/cache
unset HCCL_HOST_SOCKET_PORT_RANGE
