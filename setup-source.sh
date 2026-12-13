#!/usr/bin/env bash
set -euo pipefail
cd /a3
sha256sum -c SHA256SUMS
case "${1:-}" in
  mix320|seat320|dual512|chunk512|bulk512|adaptive512|quick512|lead512|jointauto512|jointbig512|joint512|jointfull512|jointroom512|jointpair512|jointmem512|jointtight512|jointwide512|jointrepc512|jointeven512|jointthree1024|jointconfirm1024|jointrush512) src=r20 ;;
  page320) src=r18 ;;
  cad320|gate320|big256|buffer320) src=r11 ;;
  *) echo 'Specify the result name from results.csv.' >&2; exit 2 ;;
esac
test -s "start-$1.sh"
revision=176f8847eb0f25a8f8c2e25c5c98e218778797f9
if [[ ! -e "$src" ]]; then
  git init -q "$src"
  git -C "$src" fetch --depth 1 https://github.com/Ascend/sglang.git "$revision"
  git -C "$src" -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
if ! git -C "$src" apply --reverse --check "../$src.patch" 2>/dev/null; then
  git -C "$src" apply --check "../$src.patch"
  git -C "$src" apply "../$src.patch"
fi
(cd "$src" && sha256sum -c "../$src.sha256")
