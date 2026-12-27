#!/usr/bin/env bash
set -euo pipefail
: "${VIMAGE:=quay.io/ascend/vllm-ascend:nightly-main-a5}"
docker run --rm --network none --device=/dev/davinci_manager --device=/dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi:ro -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 --cpuset-cpus "${CPUS:-192-383}" --cpuset-mems "${MEMS:-2,3}" \
 --shm-size 8g -e OMP_NUM_THREADS=1 -v "$PWD/vgresults/vprof:/profile" \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
 -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
 --entrypoint bash "$VIMAGE" -c '
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH
python3 -c "from torch_npu.profiler.profiler import analyse; analyse(\"/profile\", max_process_number=4, export_type=[\"text\",\"db\"])"
'
find vgresults/vprof -name 'ascend_pytorch_profiler_*.db' -o -name kernel_details.csv
