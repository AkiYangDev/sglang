set -eu
echo "DeepSeek V4.1 Flash 1214   |   4 x Ascend 950DT   |   TP1 DP4 EP4"
for project in vllm vllm-ascend; do
    echo "$project $(git -C /vllm-workspace/$project rev-parse HEAD)"
done
lscpu | grep -E 'Architecture:|Thread.s. per core:|CPU max MHz:'
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
ls -m /dev/davinci[0-9]*
head -1 /usr/local/Ascend/driver/version.info
grep -hE "^(version|innerversion)=" "$ASCEND_HOME_PATH"/aarch64-linux/ascend_toolkit_install.info
python3 -I - <<'PY'
import sys
from importlib.metadata import version
print('python',sys.version.split()[0])
for p in ('torch','torch_npu','vllm','vllm_ascend','transformers','memfabric_hybrid'):
 print(p,version(p))
from pathlib import Path
import collections,struct,json
c=collections.Counter()
files=sorted(Path('/weights').glob('*.safetensors'))
for f in files:
 with f.open('rb') as h:
  for name,s in json.loads(h.read(struct.unpack('<Q',h.read(8))[0])).items():
   if name=='__metadata__': continue
   a,b=s["data_offsets"]
   c['Engram '+s['dtype'] if 'engram' in name else 'other tensors']+=b-a
print(len(files), "shards, on-disk tensor data (GiB)")
for name,size in sorted(c.items()):print(f'  {name:<18}{size/2**30:9.3f}')
PY
