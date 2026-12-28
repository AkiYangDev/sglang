set -eu
cd /work
exec >/out/$TAG.test 2>&1
until grep -q 'ready to roll' /out/$TAG.log; do sleep 3; done
for mode in smoke order stress chunk; do
  python3 -I check.py "$mode"
  mv /out/$mode.jsonl /out/$TAG-$mode.jsonl
done
python3 -I -u trial.py "$TAG"
