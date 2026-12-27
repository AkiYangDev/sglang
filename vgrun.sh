#!/usr/bin/env bash
set -euo pipefail
tag=${1:-vg1}
name=ds1214-fm4
VIMAGE=${VIMAGE:-quay.io/ascend/vllm-ascend:nightly-main-a5}
for f in cat.jpeg dog.jpeg; do test -f "$f"; done
for f in *.jpeg red-*.png yellow-*.png blue-*.png; do ln -sfn "../$f" "vclient/$f"; done
weights="${WEIGHTS:?Set WEIGHTS to your 1214 checkpoint directory}"
test -f "$weights/model.safetensors.index.json"

test -f "python/sglang/__init__.py"
if docker inspect "$name" >/dev/null 2>&1 || ss -lnt |grep -Eq ':30361 |:5631 |:8500 ';then exit 4;fi
mkdir -p vgresults
chmod 700 vgresults
for f in vtriton vtorch vcache; do
  if [[ -d "vresults/$f" && ! -e "vgresults/$f" ]]; then cp -a "vresults/$f" "vgresults/"; fi
done
npu-smi info >"vgresults/before-$tag"
total=$(grep -c 'Ascend950DT' "vgresults/before-$tag")
healthy=$(grep -c 'Ascend950DT.*OK' "vgresults/before-$tag")
idle=$(grep -c 'No running processes found' "vgresults/before-$tag")
(( total >= 4 && healthy == total && idle == total )) || { echo 'Check NPU health and existing jobs'; exit 3; }
devices=()
for dev in davinci{0..3} davinci_manager hisi_hdc ummu uburma ubcore ubmempfd ubagg hisi_soc_cache_mgmt;do devices+=("--device=/dev/$dev");done
docker run -d --name "$name" --log-driver none --tmpfs /tmp:rw,exec,size=30g --tmpfs /root/.cache:rw,exec,size=8g --pids-limit 65536 --network host --shm-size 256g --cpuset-cpus "${CPUS:-192-383}" --cpuset-mems "${MEMS:-2,3}" --ulimit memlock=-1:-1 -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 "${devices[@]}" \
 -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
 -v "$PWD:/work:ro" -v "$PWD/vgresults:/out" -v "$weights:/weights:ro" -w /workspace \
 -e TAG="$tag" -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_EXTENSIONS_DIR=/out/vtorch -e TRITON_CACHE_DIR=/out/vtriton -e CANNBOTDSL_CACHE_DIR=/out/vdsl \
 --entrypoint bash "$VIMAGE" /work/vgserve.sh
nohup python3 sampler.py </dev/null >"vgresults/$tag.samples" 2>&1 &
