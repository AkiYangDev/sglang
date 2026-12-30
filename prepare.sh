#!/bin/bash
# Run in a new results directory. No changes to existing SGLang checkouts.
set -euo pipefail
base=efb13ec7f0c2924fad16d4f16720665fafa0ddf1
gate=88094dcc00a44f9d5bc9d1def0d81ec0203920e4
adapter=d5a3018a98c9011c708a15b9cf61242e2715cebb
adapter_v2=149e54a861c6d3a9c197bfe964c3267d76cd9b47
integration=77bf610f301ffd68fdbb1dc5f0f1608210c5f896
git clone --no-checkout --filter=blob:none https://github.com/sgl-project/sglang.git src
git -C src fetch origin "$base" "$gate" "$adapter" "$adapter_v2" "$integration"
git -C src checkout --detach "$base"
snapshot() {
  test "$(git -C src rev-parse HEAD:python/sglang)" = "$2"
  git -C src archive --format=tar.gz HEAD python/sglang > "$1.tar.gz"
}
apply_pr() {
  git -C src -c user.name=benchmark -c user.email=benchmark@example.invalid merge --no-ff --no-edit "$1"
}
apply_pr "$gate"
apply_pr "$adapter"
apply_pr "$integration"
apply_pr "$adapter_v2"
snapshot stack 1978e2f84f33b20a25f2ec95121402e4b172f787
mkdir stack
tar -xzf stack.tar.gz -C stack
