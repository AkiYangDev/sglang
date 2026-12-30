#!/usr/bin/env bash
set -euo pipefail
sed 's@/work/wrap.sh@/work/run_gate.sh@;s@davinci{0..3}@davinci0@;s/ASCEND_RT_VISIBLE_DEVICES=0,1,2,3/ASCEND_RT_VISIBLE_DEVICES=0/' launch84.sh > probe_launch.sh
sed '/^export SGLANG_NPU_VIT_FUSION/,$d' serve84.sh >run_gate.sh
echo 'exec timeout 300s python3 -Bu /work/verify.py' >> run_gate.sh
bash probe_launch.sh gate >gate.cid
cid=$(cat gate.cid)
x=$(docker wait "$cid")
docker rm "$cid" >/dev/null
tail -6 gresults/gate.log
test "$x" = 0
