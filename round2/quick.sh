#!/usr/bin/env bash
set -euo pipefail
cd /work
engine=$1
if [ "$engine" = v ]; then cd /work/vclient; fi
test ! -f /out/quick.log
exec > >(tee /out/quick.log) 2>&1
run() { echo "+ $*"; "$@"; }
if [ "$engine" = sg ]; then run python3 -I ready.py; fi
run python3 -I check.py smoke
run python3 -I measure.py 1 text/1/8 one/1/12 three/1/12 large/1/12
run python3 -I measure.py 2 one/4/24 three/4/24 large/4/24 three/8/32
run python3 -I check.py order
run python3 -I check.py stress chunk
if [ "$engine" = sg ]; then run python3 -I graph.py; fi
cd /work
run python3 -I padding.py "$engine"
echo QUICK_OK
