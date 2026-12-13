#!/usr/bin/env bash
set -euo pipefail
cd /a3
sha256sum -c SHA256SUMS
revision=8b770f9f722d0d7ab283638e700e498389de728a
if [[ ! -e r42 ]]; then
    git init -q r42
    git -C r42 fetch --depth 1 https://github.com/AkiYangDev/sglang.git "$revision"
    git -C r42 -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
test "$(git -C r42 rev-parse HEAD)" = "$revision"
(cd r42 && sha256sum -c ../source.sha256)
target=r42/python/sglang/kernels/ops/speculative/cache_locs.py
if ! cmp -s cache_locs.py "$target"; then
    echo 'ba9267748ae9cd543f46cd4d75a47401a50b4c65dd4296f9bd10bdbfaf5a06f5  '"$target" | sha256sum -c -
    cp cache_locs.py "$target"
fi
cmp cache_locs.py "$target"
