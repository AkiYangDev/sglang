#!/bin/bash
# Run in a new results directory. No changes to existing SGLang checkouts.
set -euo pipefail
base=25e6957dc9bd1891268dd726d432f72a2e9eaa35
gate=1cc38c2adb9645060507fe8b2bc2fff84bf551f6
adapter=6b98f7a0513823d63da5638f221fffb5b15ce283
integration=13f2e6256ea99263be3d9b73dc00b2d0ba84fcbf
ref=fd5cd0a24dfc2b2a0323b6e0840e617220bb4769
git clone --no-checkout --filter=blob:none https://github.com/sgl-project/sglang.git src
git -C src fetch origin "$base" "$gate" "$adapter" "$integration"
git -C src fetch https://github.com/randgun/sglang.git "$ref"
git -C src checkout --detach "$base"
snapshot() {
  test "$(git -C src rev-parse HEAD:python/sglang)" = "$2"
  git -C src archive --format=tar.gz HEAD python/sglang > "$1.tar.gz"
}
apply_pr() {
  git -C src -c user.name=benchmark -c user.email=benchmark@example.invalid merge --no-ff --no-edit "$1"
}
snapshot base f228d39f48592214889b700d17644e2d70923235
apply_pr "$gate"
apply_pr "$adapter"
apply_pr "$integration"
snapshot stack f0bebbbd9070d4c39054e0e000ec730104e81726
python3 make_ref.py src
for tree in base stack ref;do
  mkdir "$tree"
  tar -xzf "$tree.tar.gz" -C "$tree"
  (cd "$tree" && sha256sum --quiet -c "../$tree.sha")
done
# On 32-core EP8 without URMA, match DeepGEMM's default general Combine.
cp -a ref refht
dispatcher=refht/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py
grep -Fq 'low_latency=not is_prefill,' "$dispatcher"
sed -i 's/low_latency=not is_prefill,/low_latency=False,/' "$dispatcher"
