#!/usr/bin/env bash
set -euo pipefail
cd /a3
sha256sum -c SHA256SUMS
revision=8b770f9f722d0d7ab283638e700e498389de728a
if [[ ! -e r37 ]]; then
    git init -q r37
    git -C r37 fetch --depth 1 https://github.com/AkiYangDev/sglang.git "$revision"
    git -C r37 -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
test "$(git -C r37 rev-parse HEAD)" = "$revision"
(cd r37 && sha256sum -c ../source.sha256)
