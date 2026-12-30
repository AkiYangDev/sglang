#!/usr/bin/env bash
# One prepared #76 directory per launch. The test operator overlay is container-local.
set -euo pipefail
tag=${1:?choose cold40 or life44}
root=${EVIDENCE:?path to the evidence checkout}/fm84
src="$root/lifetime"
case "$tag" in
  cold40) bs=40 ;;
  life44) bs=44 ;;
  *) exit 2 ;;
esac
gate=python/sglang/srt/layers/engram.py
sha256sum -c "$root/tested.sha256"
echo "653f3b96094e169f30a8ac1f109370c1be3c95e65d575542856066a150f0d108  $gate" | sha256sum -c -
git apply "$root/optimization/gate.patch"
echo "a1d2ad212b3268d076d08f582ff127ec7e86d974ae373a17f46487bcc65fd29c  $gate" | sha256sum -c -
if [[ "$tag" == life* ]]; then
  git apply "$src/residual.patch" "$src/rows.patch"
fi
cp "$root"/boundary/{instrument,limits}.py .
cp "$root"/concurrency/{bench.sh,analyze.py} .
cp "$root/rise/one_row.py" "$root/optimization/parity.py" .
cp "$src/$tag/$tag.sh" serve84.sh
python3 instrument.py
python3 "$root/rise/observe.py"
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
cases+=("n${bs}c:one:$bs" "tri$bs:three:$bs" "tri${bs}b:three:$bs")
bash bench.sh "$tag" "${cases[@]}"
grep -cF 'mapping failed with OOM' "gresults/$tag.log" || test $? = 1
docker exec -w /work "$cid" python3 -I -u parity.py | tee "$tag.parity"
docker exec -w /work "$cid" python3 -I -u limits.py prof "probe$tag" one/1/4096/4/3876
python3 "$src/memory.py" gresults/memprof "$tag-memory"
