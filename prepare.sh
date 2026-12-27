#!/usr/bin/env bash
# Run in a clean evidence directory on a four-device 950DT setup.
set -euo pipefail
: "${IMAGE:?Set IMAGE to a compatible CANN 9.3.0.P250 image}"
: "${EXT_DIR:?Set EXT_DIR to the python/sglang/srt folder of a matching CPython 3.12 aarch64 build}"
mkdir -p results
chmod 700 results
fetch_pr() {
  git init -q "$1"
  git -C "$1" fetch --depth 1 "https://github.com/sgl-project/$2.git" "refs/pull/$3/head"
  git -C "$1" cat-file -e "$4^{commit}" || git -C "$1" fetch --depth 1 "https://github.com/sgl-project/$2.git" "$4"
}
stack=6266398bd1913f3165db3c004b47924e9cb2fcfd
ops=fed157c2912974e75ea77daa3ed01f8ab24f6b90
fetch_pr stack sglang 62103 "$stack"
fetch_pr kernels sgl-kernel-npu 1291 "$ops"
git -C stack archive "$stack" python/sglang | tar xf -
for pet in cat dog; do
  git -C stack show "$stack:examples/frontend_language/quick_start/images/$pet.jpeg" > "$pet.jpeg"
done
for ext in mem_cache/rust_tree_core/mem_cache rust_extensions/_multimodal; do
  cp "$EXT_DIR/$ext".cpython-312-aarch64-linux-gnu.so "python/sglang/srt/$(dirname "$ext")/"
done
base=python/sgl_kernel_npu/sgl_kernel_npu
git -C kernels archive --format=tar.gz "$ops" \
  "$base"/implementation/torch_native/multimodal/vision.py \
  "$base"/implementation/triton/multimodal/{__init__,vision}.py \
  "$base"/operators/multimodal/{__init__,vision}.py >ops.tgz
docker run --rm --network none --entrypoint cat "$IMAGE" \
 /usr/local/python3.12.16/lib/python3.12/site-packages/triton/backends/ascend/utils.py | sed 's/-std=c++17/-std=c++20/g' > triton20.py
test -s triton20.py
