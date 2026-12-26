#!/bin/bash
set -euo pipefail
: "${SRC:?Set SRC to a local sgl-project/sglang checkout}"
base=c7cb00f0f8c7ac79bc0455caef803d4bb15dd286
mkdir run
git -C "$SRC" archive "$base" python | tar -x -C run
cp *.py *.sh run/
cd run
mkdir -p candidate
for n in 53718 53757 53837; do
    while read -r f; do
        mkdir -p "candidate/$(dirname "$f")"
        cp "$f" "candidate/$f"
    done < <(awk '/^diff --git / {print substr($3,3)}' "../$n.patch")
    (cd candidate && patch -s -p1 < "../../$n.patch")
done
cp -r python swa_python
(cd swa_python && patch -s -p2 < ../../59599.patch)
p=python/sglang
cp candidate/$p/kernels/ops/embeddings/engram_gate.py $p/kernels/ops/embeddings/test_pr_kernel.py
sed 's/sglang.kernels.ops.embeddings.engram_gate import/sglang.kernels.ops.embeddings.test_pr_kernel import/' candidate/$p/srt/layers/engram.py > $p/srt/layers/test_pr_gate.py
cp candidate/$p/api/v1/api_types.py $p/api/v1/test_pr_api.py
sed 's/sglang.api.v1.api_types import/sglang.api.v1.test_pr_api import/' $p/srt/entrypoints/api_contract.py > $p/srt/entrypoints/test_pr_contract.py
cp candidate/$p/srt/entrypoints/openai/serving_tokenize.py $p/srt/entrypoints/openai/candidate_tok.py
python instrumentation.py
