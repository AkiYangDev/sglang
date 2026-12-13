#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./mcenv.sh
exec mooncake_master --rpc_address=127.0.0.1 --rpc_port=31482 \
  --metrics_host=127.0.0.1 --metrics_port=31483 --enable_offload=true \
  --offload_on_evict=true --eviction_high_watermark_ratio=0.000001 \
  --eviction_ratio=1 --offloading_queue_limit=300000 --default_kv_lease_ttl=5000
