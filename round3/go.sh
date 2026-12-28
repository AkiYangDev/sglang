set -eu
cd /work
exec >/out/$TAG.test 2>&1
until grep -q 'ready to roll' /out/$TAG.log; do sleep 4; done
for mode in smoke order stress chunk; do
  python3 -I check.py "$mode"
  mv /out/$mode.jsonl /out/$TAG-$mode.jsonl
done
python3 -I -u trial.py "$TAG"

if [ "$TAG" = "host" ]; then
    python3 -I -u mixed.py >/out/mixed.log 2>&1
fi

if [ "$TAG" = "room" ]; then
    python3 -I -u mixed.py >/out/room-mix.log 2>&1
    python3 -I -u balanced.py sg >/out/balanced.log 2>&1
fi
