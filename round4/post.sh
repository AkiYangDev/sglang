#!/usr/bin/env bash
set -eu
cd /work
test -f /out/$TAG.test
grep -q PROFILE_OK /out/$TAG.test
python3 -I -u balanced.py sg > /out/balanced.log 2>&1
python3 -I -u mixed.py > /out/mixed.log 2>&1
for i in 1 2; do
  python3 -I -u oracle.py >"/out/after-$i.jsonl"
done
echo POST_OK >/out/post.log
