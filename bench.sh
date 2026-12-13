#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${P_HOST:?}" "${D_HOST:?}" "${MODEL_PATH:?}"
export NO_PROXY=127.0.0.1,localhost,"$P_HOST","$D_HOST"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD:${PYTHONPATH:-}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
set -u
caseid=$1
n=$2
c=$3
export PHASE=$4 NUM=$n
case "$PHASE" in
small) len=1024;out=32;;
prime) len=131072;out=16;;
formal) len=131072;out=1024;;
*) exit 2;;
esac
[[ $caseid =~ ^[a-zA-Z0-9_]+$ ]]
((n>=c && c>=1 && n<=10 && len>=128 && len<=1000000 && out>0 && out<=1024))
exec 9>ais.lock
flock -n 9
mkdir "$caseid"
export AIS_CASE=$caseid INPUT_LEN=$len
python3 - "$n" "$c" "$len" "$out" <<'PY'
import json,os,sys
from pathlib import Path
n,c,l,o=map(int,sys.argv[1:])
dst=Path(os.environ['AIS_CASE']).resolve()
data=dst/'samples.jsonl'
data.write_text(''.join(json.dumps(dict(question=str(i),answer='',max_out_len=o))+'\n' for i in range(n)))
s=Path('base.py').read_text()
for a,b in [('128k1k-fixed-ids','pooled90'),('__SAMPLES__',str(data)),('__MODEL__',os.environ['MODEL_PATH']),('batch_size=448,',f'batch_size={c},'),('host_port=30000,','host_port=31153,'),('max_out_len=1024,',f'max_out_len={o},')]:
 assert s.count(a)==1,a
 s=s.replace(a,b)
(dst/'run_cfg.py').write_text(s)
PY
[[ ${CFG_ONLY:-0} == 1 ]] && exit 0
curl --max-time 10 -sfS http://127.0.0.1:31153/v1/models
for u in $P_HOST:31151 $D_HOST:31152;do curl --max-time 10 -fsS http://$u/metrics >"$caseid/${u##*:}.before";done
python3 -c 'from ais_bench.benchmark.cli.main import main;main()' "$PWD/$caseid/run_cfg.py" --mode perf --debug --num-warmups 0 --work-dir "$PWD/$caseid" 2>&1 | tee "$caseid.log"
for u in $P_HOST:31151 $D_HOST:31152;do curl --max-time 10 -fsS http://$u/metrics >"$caseid/${u##*:}.after";done
