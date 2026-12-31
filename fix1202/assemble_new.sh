#!/usr/bin/env bash
# Run from a clone of sgl-project/sglang. Use a new directory.
set -euo pipefail
out=${1:-"$PWD/moe16-check"}
here=$(cd "$(dirname "$0")" && pwd)
upstream=https://github.com/sgl-project/sglang.git
base=b57aaa8a164e55cb1c982896d6b3d7ac356f7f20
gate=542ee85290a11bedebc226588ec96f9aa3975d40
visual=df573ba57f5ad07c7e62d52b79bfe2430d71eb3c
integration=b1ed2e075da95e96a53fce12a8f495da67c556d4
routing=0d88ae6dcda64314d7548c59e8a58f5795c6f5ec
# MoE source: randgun/sglang fd5cd0a24dfc2b2a0323b6e0840e617220bb4769
git fetch --no-tags "$upstream" "$base" "$gate" "$integration" "$routing" "$visual"
mkdir -p "$out"
git worktree add --detach "$out/combo" "$base"
for rev in "$gate" "$integration" "$routing" "$visual";do
  git -C "$out/combo" merge --no-edit --no-ff "$rev"
done
git worktree add --detach "$out/ref" "$(git -C "$out/combo" rev-parse HEAD)"
git -C "$out/ref" apply --index "$here/refnew.patch"
git -C "$out/ref" commit -m "Benchmark only: 1202 MoE on refreshed integration"
for pair in combo:63d8417850ae62835dfbcd98cc15882be0bf888c ref:9ddfeab80fcf16279bd0615179c0e934555ef8cc;do
  name=${pair%:*}
  test "$(git -C "$out/$name" rev-parse HEAD:python/sglang)" = "${pair#*:}"
  echo "$name verified"
done
