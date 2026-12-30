#!/usr/bin/env bash
# One prepared #76 directory per launch. The test operator overlay is container-local.
set -euo pipefail
tag=${1:?choose xl36, xl40, arg64, gg44 or gg40}
root=${EVIDENCE:?path to the evidence checkout}/fm84
src="$root/rise"
case "$tag" in
  xl36) bs=36; rounds=3 ;;
  xl40) bs=40; rounds=2 ;; # Second round OOM in this experiment.
  arg64) bs=64; rounds=2 ;;
  gg44) bs=44; rounds=3 ;;
  gg40) bs=40; rounds=3 ;;
  *) exit 2 ;;
esac
gate=python/sglang/srt/layers/engram.py
sha256sum -c "$root/tested.sha256"
echo "653f3b96094e169f30a8ac1f109370c1be3c95e65d575542856066a150f0d108  $gate" | sha256sum -c -
git apply "$root/optimization/gate.patch"
echo "a1d2ad212b3268d076d08f582ff127ec7e86d974ae373a17f46487bcc65fd29c  $gate" | sha256sum -c -
cp "$root"/boundary/{instrument,limits}.py .
cp "$root"/concurrency/{bench.sh,analyze.py} .
cp "$src/one_row.py" "$root/optimization/parity.py" .
cp "$src/$tag/$tag.sh" serve84.sh
python3 instrument.py
python3 "$src/observe.py"
sed -e "s/DEEPEP_HCCL_BUFFSIZE=256/DEEPEP_HCCL_BUFFSIZE=$((bs*4+16))/" \
    -e 's@-e HOLD_MIB=@-e ASCEND_PROCESS_LOG_PATH=/out/cannlog -e HOLD_MIB=@' \
    "$root/launch84.sh" >launch84.sh
bash launch84.sh "$tag" >"$tag.cid"
cid=$(cat "$tag.cid")
cleanup() {
  docker stop -t 12 "$cid" || true
  docker rm "$cid"
}
trap cleanup EXIT
python3 sample.py "$tag" >"gresults/$tag.samples" &
cases=(warm:one:4 "n$bs:one:$bs" "n${bs}b:one:$bs")
if ((rounds == 3)); then cases+=("n${bs}c:one:$bs"); fi
if [[ "$tag" == gg40 ]]; then cases+=(tri40:three:40 tri40b:three:40); fi
bash bench.sh "$tag" "${cases[@]}"
if [[ "$tag" == gg44 ]]; then
  bash bench.sh "$tag" tri44:three:44 tri44b:three:44
fi
grep -cF 'mapping failed with OOM' "gresults/$tag.log" || test $? = 1
if [[ "$tag" == arg64 ]]; then
  docker exec -w /work "$cid" python3 -I -u parity.py | tee "$tag.parity"
fi
