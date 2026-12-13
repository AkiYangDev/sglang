#!/usr/bin/env bash
set -euo pipefail
cd /a3
sha256sum -c SHA256SUMS
case "${1:-pr}" in
  pr) checkout=r11
      url=https://github.com/AkiYangDev/sglang.git
      revision=7d26a5fdd5f137ac023521e1945f9b2c1e3876f0 ;;
  initial) checkout=trial
      url=https://github.com/Ascend/sglang.git
      revision=c5b9a8f3641f29042ac182c0427de5c7bbc9279f ;;
  *) echo 'Choose pr or initial' >&2; exit 2 ;;
esac
if [[ ! -e "$checkout" ]]; then
  git init -q "$checkout"
  git -C "$checkout" fetch --depth 1 "$url" "$revision"
  git -C "$checkout" -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
test "$(git -C "$checkout" rev-parse HEAD)" = "$revision"
if [[ "$checkout" = trial ]]; then
  if git -C trial apply --reverse --check ../initial.patch 2>/dev/null; then
    echo 'Initial patch already present'
  else
    git -C trial apply --check ../initial.patch
    git -C trial apply ../initial.patch
  fi
fi
(cd "$checkout" && sha256sum -c "../$checkout.sha256")
echo "$checkout at $revision"
