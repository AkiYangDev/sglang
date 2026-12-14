#!/usr/bin/env bash
set -euo pipefail
cd /a3
sha256sum -c SHA256SUMS
revision=8b770f9f722d0d7ab283638e700e498389de728a
if [[ ! -e r52 ]]; then
    git init -q r52
    git -C r52 fetch --depth 1 https://github.com/AkiYangDev/sglang.git "$revision"
    git -C r52 -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
test "$(git -C r52 rev-parse HEAD)" = "$revision"
(cd r52 && sha256sum -c ../source.sha256)
target=r52/python/sglang/kernels/ops/speculative/cache_locs.py
if ! cmp -s cache_locs.py "$target"; then
    echo 'ba9267748ae9cd543f46cd4d75a47401a50b4c65dd4296f9bd10bdbfaf5a06f5  '"$target" | sha256sum -c -
    cp cache_locs.py "$target"
fi
cmp cache_locs.py "$target"
target=r52/python/sglang/srt/hardware_backend/npu/moe/topk.py
if ! cmp -s topk.py "$target"; then
    echo '578bef6fb5ee5cd6ffeb0327f856bde53a24e60ebfcd1f78aabfe131bf393222  '"$target" | sha256sum -c -
    cp topk.py "$target"
fi
cmp topk.py "$target"
