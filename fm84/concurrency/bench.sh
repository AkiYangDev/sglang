#!/usr/bin/env bash
set -euo pipefail
tag=$1
shift
cid=$(cat "$tag.cid")
log=gresults/$tag.log
for ((i=0;i<330;i++)); do
  test "$(docker inspect -f '{{.State.Running}}' "$cid")" = true || exit 1
  if grep -qs 'ready to roll' "$log" && curl -fsS http://127.0.0.1:30361/v1/models |grep -q dsv41-1214; then break; fi
  sleep 3
done
grep -q 'ready to roll' "$log"
test "$(grep -c 'held_MiB 12288' gresults/$tag.hold)" = 4
grep 'TP0 .*max_total_num_tokens=' "$log" |tail -1
for spec in "$@"; do
  IFS=: read -r name case n <<<"$spec"
  fill=3876
  [ "$case" != three ] || fill=3474
  file=$tag-$name
  test ! -e "gresults/$file.jsonl"
  start=$(wc -c <"$log")
  echo "$file $case C=$n $(date -Is)"
  docker exec -w /work "$cid" python3 -I -u limits.py test "$file" "$case/$n/4096/1024/$fill"
  sleep 1
  tail -c "+$((start+1))" "$log" |grep -E 'TP0 .*([bB]atch,|retract|out of memory|watchdog|[Ee]rror)' > "gresults/$file.events" || true
  python3 analyze.py gresults/$file
done
