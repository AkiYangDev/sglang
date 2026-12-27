#!/usr/bin/env bash
# Start only in the matching container. The formal windows must be over.
set -euo pipefail
engine=$1
cd /work
if [ "$engine" = v ]; then cd /work/vclient; fi
for i in {1..1400}; do
    if grep -q '^RUN_EXIT=' /out/long.log; then break; fi
    sleep 8
done
grep -qx RUN_COMPLETE /out/long.log
grep -qx 'RUN_EXIT=0' /out/long.log
test ! -f /out/hot.log
exec > >(tee /out/hot.log) 2>&1
for run in 4 5 6; do
    echo "+ python3 -I measure.py $run one/1/12 three/1/12 large/1/12"
    python3 -I measure.py "$run" one/1/12 three/1/12 large/1/12
done
echo HOT_OK
echo "+ python3 -I measure.py profile 1 three"
python3 -I measure.py profile 1 three
echo PROFILE_OK
