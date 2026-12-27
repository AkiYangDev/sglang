#!/usr/bin/env bash
set -euo pipefail
tag=${1:-off4}
name=ds1214-fm4
weights="${WEIGHTS:?Set WEIGHTS to your 1214 checkpoint directory}"
test -f "$weights/model.safetensors.index.json"

test -f "python/sglang/__init__.py"
if docker inspect "$name" >/dev/null 2>&1 || ss -lnt |grep -Eq ':30361 |:5631 |:8500 ';then exit 4;fi
mkdir -p gresults
chmod 700 gresults
for f in dsl5 triton5 torch5; do
  if [[ -d "results/$f" && ! -e "gresults/$f" ]]; then cp -a "results/$f" "gresults/"; fi
done
npu-smi info >"gresults/before-$tag"
total=$(grep -c 'Ascend950DT' "gresults/before-$tag")
healthy=$(grep -c 'Ascend950DT.*OK' "gresults/before-$tag")
idle=$(grep -c 'No running processes found' "gresults/before-$tag")
(( total >= 4 && healthy == total && idle == total )) || { echo 'Check NPU health and existing jobs'; exit 3; }
devices=()
for dev in davinci{0..3} davinci_manager hisi_hdc ummu uburma ubcore ubmempfd ubagg hisi_soc_cache_mgmt;do devices+=("--device=/dev/$dev");done
docker run -d --name "$name" --log-driver none --tmpfs /tmp:rw,exec,size=30g --tmpfs /root/.cache:rw,exec,size=8g --pids-limit 65536 --network host --shm-size 256g --cpuset-cpus "${CPUS:-192-383}" --cpuset-mems "${MEMS:-2,3}" --ulimit memlock=-1:-1 -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 -e HCCL_DETERMINISTIC=strict "${devices[@]}" \
 -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
 -v "$PWD:/work:ro" -v "$PWD/gresults:/out" -v "$weights:/weights:ro" -w /tmp \
 -v "$PWD/triton20.py:/usr/local/python3.12.16/lib/python3.12/site-packages/triton/backends/ascend/utils.py:ro" \
 -e TAG="$tag" -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 -e HCCL_OP_EXPANSION_MODE=AIV -e DEEPEP_HCCL_BUFFSIZE=640 -e HCCL_CONNECT_TIMEOUT=900 -e SGLANG_WARMUP_TIMEOUT=1200 -e SGLANG_USE_CUSTOM_TRITON_KERNEL_CACHE=0 -e RAYON_NUM_THREADS=8 \
 -e SGLANG_RUST_BUILD_MODE=never -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_EXTENSIONS_DIR=/out/torch5 -e TRITON_CACHE_DIR=/out/triton5 -e CANNBOTDSL_CACHE_DIR=/out/dsl5 \
 --entrypoint bash "${IMAGE:?Set IMAGE as in prepare.sh}" /work/graph-serve.sh
nohup python3 sampler.py </dev/null >"gresults/$tag.samples" 2>&1 &
