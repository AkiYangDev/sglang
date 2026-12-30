#!/usr/bin/env bash
set -euo pipefail

# Start in a fresh checkout of this evidence directory.
here=$PWD
git clone --no-checkout --filter=blob:none https://github.com/sgl-project/sglang.git stack
gate=070cf29ceac114e321d061ec215a8b1587b66887
moe=4f36102efeeaab2f9634aa674eda9c6456230ef3
adapter=1f0702d8e4a393e7f4d406d7a8345d564f656a4d
git -C stack fetch origin "$gate" "$moe" "$adapter"
git -C stack checkout --detach "$gate"
for sha in "$moe" "$adapter"; do
    git -C stack -c user.name=local -c user.email=local@example.invalid merge --no-edit --no-ff "$sha"
done
test "$(git -C stack rev-parse HEAD:python/sglang)" = 87c750ea4ffe3a7646cb849e2222349c1fe91811

git clone --no-checkout https://github.com/AkiYangDev/DeepGEMM-Ascend.git dg
git -C dg checkout --detach ecd80ded062721b82b7e84dcf293c8fec3ea798e
git -C dg submodule update --init third-party/deep-jit third-party/magic_enum
(
    cd dg
    DG_BUILD_FULL=1 MAX_JOBS=2 python3 setup.py bdist_wheel --dist-dir "$here/dist"
)
python3 -m pip install --no-deps --no-index --target="$here/pkg" dist/*.whl
umask 077
python3 -c 'import secrets; print(secrets.token_hex(32))' > .admin-key
