#!/usr/bin/env bash
# One run per invocation. Run from a fresh directory after prepare.sh.
set -euo pipefail
tag=${1:?host, device, retry or room}
name=ds1214-fm4
case "$tag" in host|device|retry|room) ;; *) exit 2;; esac
if docker inspect "$name" >/dev/null 2>&1 || test -e "gresults/$tag.log"; then
  echo "Check for an existing container or results before starting." >&2
  exit 1
fi
cp serve.orig graph-serve.sh
sed -i '/^export SGLANG_NPU_USE_MULTI_STREAM=/d;s/--host 127/--load-balance-method total_requests --host 127/' graph-serve.sh
sed -i '2i export SGLANG_NPU_USE_MULTI_STREAM=1' graph-serve.sh
if [[ "$tag" == host || "$tag" == room ]]; then
  sed -i 's/"replication":"per_node"/"replication":"per_node","pool":{"offload_scales":true}/' graph-serve.sh
  grep -q offload_scales graph-serve.sh
fi
if [[ "$tag" == room ]]; then
  sed -i 's/--max-running-requests 8 /--max-running-requests 16 /;s/--max-total-tokens 8192 /--max-total-tokens 16384 /;s/--cuda-graph-bs-decode 1 2 /--cuda-graph-bs-decode 1 2 3 4 /' graph-serve.sh
fi
bash graph-run.sh "$tag"
test "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$name")" = "$PWD"
entry=go.sh
if [[ "$tag" == retry ]]; then entry=early.sh; fi
docker exec -w /work "$name" bash "$entry"
tail -n 8 "gresults/$tag.test"
case "$tag" in
  host) cat gresults/mixed.log ;;
  room) cat gresults/room-mix.log; tail -n 6 gresults/balanced.log ;;
esac
