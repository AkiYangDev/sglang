#!/usr/bin/env bash
# Use the same prepared directory and device mappings as round3.
set -euo pipefail
tag=${1:?select mc2, hybrid or tight}
case "$tag" in
    mc2) prefill=allgather; capacity=128 ;;
    hybrid) prefill=fused_op; capacity=128 ;;
    tight) prefill=fused_op; capacity=4 ;;
    *) exit 2 ;;
esac
name=ds1214-fm4
if docker inspect "$name" >/dev/null 2>&1 || test -e "gresults/$tag.log"; then
  echo "Check existing services and results before launching" >&2
  exit 1
fi
sed -e '2i export SGLANG_NPU_USE_MULTI_STREAM=1' \
    -e "2i export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$capacity" \
    -e 's/"replication":"per_node"/"replication":"per_node","pool":{"offload_scales":true}/' \
    -e "s/\"prefill\":\"fused_op\",\"decode\":\"fused_op\"/\"prefill\":\"$prefill\",\"decode\":\"low_latency\"/" \
    -e 's/--max-running-requests 8 /--max-running-requests 16 /' \
    -e 's/--max-total-tokens 8192 /--max-total-tokens 16384 /' \
    -e 's/--cuda-graph-bs-decode 1 2 /--cuda-graph-bs-decode 1 2 3 4 /' \
    -e 's/--host 127/--load-balance-method total_requests --host 127/' \
    serve.orig >graph-serve.sh
grep -q '"decode":"low_latency"' graph-serve.sh
bash graph-run.sh "$tag"
test "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$name")" = "$PWD"
docker exec -w /work "$name" bash candidate.sh
tail -n 6 "gresults/$tag.test"
