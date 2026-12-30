#!/bin/bash
# Run in a new results directory. No changes to existing SGLang checkouts.
set -euo pipefail
base=efb13ec7f0c2924fad16d4f16720665fafa0ddf1
gate=88094dcc00a44f9d5bc9d1def0d81ec0203920e4
adapter=d5a3018a98c9011c708a15b9cf61242e2715cebb
integration=77bf610f301ffd68fdbb1dc5f0f1608210c5f896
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
snapshot base 63edc79482d05137c33ec04e69ee406ff8768565
apply_pr "$gate"
snapshot gate 32eeefcd32ec886755da64f56da854d24f850bd8
apply_pr "$adapter"
apply_pr "$integration"
snapshot stack 472e67d3879ace04ddb7976cb3b17ecd88294e71
python3 make_ref.py src
for tree in base gate stack ref; do
  mkdir "$tree"
  tar -xzf "$tree.tar.gz" -C "$tree"
done
