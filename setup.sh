#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
rev=f009ce98cb55440a35375756a4e05fc311159e90
if [[ ! -d src/python/sglang ]]; then
  git init -q src
  git -C src fetch --depth=1 https://github.com/Ascend/sglang.git "$rev"
  git -C src checkout --detach FETCH_HEAD
fi
test "$(git -C src rev-parse HEAD)" = "$rev"
echo '6f160d9583fa2f79d2d976ae45edfcd27f057160aef6b60c5ea6dff9bfcb8934  src/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py' | sha256sum -c -
mkdir -p client
test ! -e client/python
cp -a src/python client/
python3 capture.py client/python
