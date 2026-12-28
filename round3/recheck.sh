#!/usr/bin/env bash
set -eu
cd /work
until grep -q BALANCED_OK /out/balanced.log 2>/dev/null; do sleep 3; done
for i in 1 2; do
  python3 -I -u oracle.py >"/out/after-$i.jsonl"
done
echo RECHECK_OK
