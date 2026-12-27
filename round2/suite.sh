#!/usr/bin/env bash
set -eu -o pipefail
cd /work
engine=$1
log=/out/long.log
set -C
: > "$log"
exec >>"$log" 2>&1
trap 'echo "RUN_EXIT=$?"' EXIT
for i in {1..360}; do
    if grep -qx QUICK_OK /out/quick.log; then break; fi
    sleep 5
done
grep -qx QUICK_OK /out/quick.log
python3 -I - <<'PY'
import json
from pathlib import Path
for task, n in (("smoke",7),("stress",32),("chunk",16),("order",62)):
    rows=list(map(json.loads,Path("/out", task+".jsonl").read_text().splitlines()))
    assert len(rows)==n and all(r['finish']=='stop' for r in rows)
    assert all(r['ok'] for r in rows if r.get("tag")!="574")
print("Basic accuracy gate passed")
PY
date -u
python3 -I -u load.py "$engine" route
date -u
python3 -I -u load.py "$engine" matrix
date -u
if [ "$engine" = sg ]; then
    python3 -I -u steady.py sg 3600 8
    date -u
fi
echo RUN_COMPLETE
