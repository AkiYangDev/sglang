#!/usr/bin/env bash
# Run inside a fresh, prepared Issue 76 checkout. One invocation per directory.
set -euo pipefail
tag=${1:?choose base64, back64, opt64, tuned64, config64, qa or gate}
root=${EVIDENCE:?export the path to the evidence checkout}/fm84
src=$root/optimization
gate=python/sglang/srt/layers/engram.py
cases=(warm:one:4 n64:one:64 n64b:one:64)
config=$tag
case "$tag" in
  base64|config64) cases=(warm:one:4 n64:one:64) ;;
  back64|opt64|tuned64) ;;
  gate) config=opt64 ;;
  qa) ;;
  *) exit 2 ;;
esac

sha256sum -c "$root/tested.sha256"
echo "653f3b96094e169f30a8ac1f109370c1be3c95e65d575542856066a150f0d108  $gate" | sha256sum -c -
cp "$root"/boundary/{instrument,limits}.py .
cp "$root"/concurrency/{bench.sh,analyze.py} .
cp "$src/$config/$config.sh" serve84.sh
cp "$src"/{verify,cpu_check,parity}.py .
cp "$gate" orig.py
if [[ "$tag" == opt64 || "$tag" == tuned64 || "$tag" == gate || "$tag" == qa ]]; then
  git apply "$src/gate.patch"
  echo "a1d2ad212b3268d076d08f582ff127ec7e86d974ae373a17f46487bcc65fd29c  $gate" | sha256sum -c -
  cp "$gate" engram.py
fi
if [[ "$tag" == qa ]]; then
  python3 "$src/check_live.py"
fi
python3 instrument.py
sed -e 's/DEEPEP_HCCL_BUFFSIZE=256/DEEPEP_HCCL_BUFFSIZE=272/' \
    -e 's@-e HOLD_MIB=@-e ASCEND_PROCESS_LOG_PATH=/out/cannlog -e HOLD_MIB=@' \
    "$root/launch84.sh" >launch84.sh

if [[ "$tag" == gate ]]; then
  exec bash "$src/gate.sh"
fi

bash launch84.sh "$tag" >"$tag.cid"
cid=$(cat "$tag.cid")
cleanup() {
  docker stop -t 12 "$cid" || true
  docker rm "$cid"
}
trap cleanup EXIT
python3 sample.py "$tag" >"gresults/$tag.samples" &
probe() {
  docker exec -w /work "$cid" python3 -I -u parity.py | tee "$1"
}
if [[ "$tag" == qa ]]; then
  until grep -qs 'ready to roll' gresults/qa.log; do
    test "$(docker inspect -f '{{.State.Running}}' "$cid")" = true
    sleep 2
  done
  test "$(grep -c 'held_MiB 12288' gresults/qa.hold)" = 4
  wc -l gresults/verified*.tsv >qa.before
  probe qa.parity
  wc -l gresults/verified*.tsv
  exit 0
fi

bash bench.sh "$tag" "${cases[@]}"
if [[ "$tag" == config64 ]]; then
  probe config64.parity
  probe config64.repeat
  bash bench.sh "$tag" n64b:one:64
  probe config64.p2
  probe config64.p3
fi
grep -F 'mapping failed with OOM' "gresults/$tag.log" >"$tag.warnings" || test $? = 1
wc -l "$tag.warnings"
if [[ "$tag" == opt64 || "$tag" == tuned64 ]]; then
  probe "$tag.parity"
fi
if [[ "$tag" == opt64 ]]; then
  docker exec -w /work "$cid" python3 -I cpu_check.py
fi
