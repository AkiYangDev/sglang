#!/usr/bin/env bash
# Run from a clone of sgl-project/sglang. Use a new directory.
set -euo pipefail
out=${1:-"$PWD/moe16-src"}
here=$(cd "$(dirname "$0")" && pwd)
upstream=https://github.com/sgl-project/sglang.git
base=907eab4df0cf1507d11df214226b3f63f91b4439
gate=5569052ae88578a57080f3f68a40e21e5e05532a
provider=3e229b02d2ac6b32291627659631be16833f2284
integration=32f767153cd0e7cdeb61a39e6d76b7ee3686ee1b
routing=fa0dc757f757ffd4a8888940877b8388b7f482b2
# MoE source: randgun/sglang fd5cd0a24dfc2b2a0323b6e0840e617220bb4769
git fetch --no-tags "$upstream" "$base" "$gate" "$provider" "$integration" "$routing"
mkdir -p "$out"
git worktree add --detach "$out/main" "$base"
git worktree add --detach "$out/route" "$base"
git -C "$out/route" merge --no-edit --no-ff "$routing"
git worktree add --detach "$out/combo" "$base"
for rev in "$gate" "$provider" "$integration" "$routing";do
  git -C "$out/combo" merge --no-edit --no-ff "$rev"
done
git worktree add --detach "$out/ref" "$(git -C "$out/combo" rev-parse HEAD)"
git -C "$out/ref" apply --index "$here/1202-on-main.patch"
git -C "$out/ref" commit -m "Benchmark only: 1202 MoE on the same integration tree"
for pair in main:3b60266872f628a9cc852f499ceeadb6e9d417d3 ref:64c7f7cb517f218257677fc934618ae6582f79e1 route:4c3ad6c61aec9813d600dae1f274b091ddc0bd88 combo:16d579938c19df42b9858029c84b4500e3c1a8a7;do
  name=${pair%:*}
  test "$(git -C "$out/$name" rev-parse HEAD:python/sglang)" = "${pair#*:}"
  echo "$name verified"
done
