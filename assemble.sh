#!/usr/bin/env bash
# Run from a clone of sgl-project/sglang. Use a new directory.
set -euo pipefail
out=${1:-"$PWD/moe16-src"}
here=$(cd "$(dirname "$0")" && pwd)
upstream=https://github.com/sgl-project/sglang.git
base=907eab4df0cf1507d11df214226b3f63f91b4439
gate=3c88fbe584d0a40cf1b15ea7521b194c6565a8de
visual=df573ba57f5ad07c7e62d52b79bfe2430d71eb3c
provider=3e229b02d2ac6b32291627659631be16833f2284
integration=32f767153cd0e7cdeb61a39e6d76b7ee3686ee1b
routing=fa0dc757f757ffd4a8888940877b8388b7f482b2
# MoE source: randgun/sglang fd5cd0a24dfc2b2a0323b6e0840e617220bb4769
git fetch --no-tags "$upstream" "$base" "$gate" "$provider" "$integration" "$routing" "$visual"
mkdir -p "$out"
git worktree add --detach "$out/main" "$base"
git worktree add --detach "$out/route" "$base"
git -C "$out/route" merge --no-edit --no-ff "$routing"
git worktree add --detach "$out/combo" "$base"
for rev in "$gate" "$provider" "$integration" "$routing" "$visual";do
  git -C "$out/combo" merge --no-edit --no-ff "$rev"
done
git worktree add --detach "$out/ref" "$(git -C "$out/combo" rev-parse HEAD)"
patch=1202-on-main.patch
reftree=6d4c774234eaccb016f98ff3637a6d1758e8e4a3
if [[ ${CORES:-32} == 28 ]];then
  patch=1202-28core.patch
  reftree=b1e00d7016ed261cf8fb9f6727215504b3f85e6e
fi
git -C "$out/ref" apply --index "$here/$patch"
git -C "$out/ref" commit -m "Benchmark only: 1202 MoE on the same integration tree"
for pair in main:3b60266872f628a9cc852f499ceeadb6e9d417d3 ref:$reftree route:4c3ad6c61aec9813d600dae1f274b091ddc0bd88 combo:ad128468dbe2a84651f2afa3be9013c22a0f88b7;do
  name=${pair%:*}
  test "$(git -C "$out/$name" rev-parse HEAD:python/sglang)" = "${pair#*:}"
  echo "$name verified"
done
