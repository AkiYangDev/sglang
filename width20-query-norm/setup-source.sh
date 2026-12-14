#!/usr/bin/env bash
set -euo pipefail
cd /a3
sha256sum -c SHA256SUMS
revision=8b770f9f722d0d7ab283638e700e498389de728a
if [[ ! -e r58 ]]; then
    git init -q r58
    git -C r58 fetch --depth 1 https://github.com/AkiYangDev/sglang.git "$revision"
    git -C r58 -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
test "$(git -C r58 rev-parse HEAD)" = "$revision"
(cd r58 && sha256sum -c ../source.sha256)
target=r58/python/sglang/kernels/ops/speculative/cache_locs.py
if ! cmp -s cache_locs.py "$target"; then
    echo 'ba9267748ae9cd543f46cd4d75a47401a50b4c65dd4296f9bd10bdbfaf5a06f5  '"$target" | sha256sum -c -
    cp cache_locs.py "$target"
fi
cmp cache_locs.py "$target"
target=r58/python/sglang/srt/hardware_backend/npu/moe/topk.py
if ! cmp -s topk.py "$target"; then
    echo '578bef6fb5ee5cd6ffeb0327f856bde53a24e60ebfcd1f78aabfe131bf393222  '"$target" | sha256sum -c -
    cp topk.py "$target"
fi
cmp topk.py "$target"
for target in r58/python/sglang/srt/models/deepseek_v4.py r58/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py; do
    file=${target##*/}
    case "$file" in
        deepseek_v4.py) hash=71c445ea357d75c9ed784f72b45909e736cee92d2f9085971e991a510915f73b ;;
        mega_moe.py) hash=0c5ccbdb4a91d21aad0195080486e388d624b531f9c1b0c9b77bc3463ec216ee ;;
    esac
    if ! cmp -s "$file" "$target"; then
        echo "$hash  $target" | sha256sum -c -
        cp "$file" "$target"
    fi
    cmp "$file" "$target"
done
