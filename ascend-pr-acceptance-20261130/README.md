# SGLang Ascend device acceptance

The comparisons use SGLang upstream `fd3c7f64615b944acd43c76e4f494158accb34e0` and the PR heads recorded in the two manifests. They ran on one Ascend 950DT with CANN 9.2.0, Python 3.12.15, PyTorch 2.13.0, torch_npu 2.13.0, and sgl-kernel-npu 2026.11.0.post4.

## MLA NZ backup, NPU routing and prefill metadata

Fetch the fixed commits into an existing SGLang clone. Run this from the directory containing this README and the scripts.

```bash
repo=/path/to/sglang
for rev in \
  fd3c7f64615b944acd43c76e4f494158accb34e0 \
  e067428cb6a2e0dd9cd5a177e0c5750a238f1ae4 \
  9896e29fa51c222e43add645d3523473c88aa361 \
  7c7b3e974afa691e486de93dbdef252644e04e8f
do
  git -C "$repo" fetch https://github.com/sgl-project/sglang.git "$rev"
done
python3 prepare_sources.py "$repo"
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3 validate_nz.py
python3 validate_topk.py
python3 validate_topk_graph.py
python3 validate_metadata.py
```

The fixtures load the relevant production methods from SHA-256-verified source. The NZ fixture compares complete device buffers against a CPU layout oracle and exercises the physical writer. DCP ownership is emulated on one device. The routing fixture uses real NPU operators with an isolated recorder sink, including replay of changed logits and padding counts. The metadata fixture counts ATen device-to-host copies around the builder and times synchronized batches separately. These tests isolate the changed paths from scheduling and full-model serving.

## TopK recorder

Run this from the evidence directory in the same Ascend environment. It uses the exact candidate Python tree and verifies the three baseline and candidate module hashes before importing them.

```bash
repo=/path/to/sglang
head=7d323f542ff92d96878b124b24ca8009ad9d0671
base=fd3c7f64615b944acd43c76e4f494158accb34e0
git -C "$repo" fetch https://github.com/sgl-project/sglang.git "$head"
git -C "$repo" fetch https://github.com/sgl-project/sglang.git "$base"
test "$(git -C "$repo" rev-parse "$head^{tree}")" = a87dc046e0195a7946f6030fe53461227a6b4c07
mkdir -p candidate base
git -C "$repo" -c core.autocrlf=false archive "$head" python test/registered/npu/basic_function/moe/test_npu_topk_routing_inputs.py | tar -xf - -C candidate
git -C "$repo" -c core.autocrlf=false archive "$base" \
  python/sglang/srt/eplb/expert_distribution.py \
  python/sglang/srt/hardware_backend/npu/moe/topk.py \
  python/sglang/srt/layers/moe/hash_topk.py | tar -xf - -C base
cp recorder-manifest.json source-manifest.json
export PYTHONPATH="$PWD/candidate/python" HF_HUB_OFFLINE=1
python3 graph_probe.py
python3 graph_probe.py --profile
python3 graph_probe.py --profile-hash
(cd candidate && python3 -m pytest -q test/registered/npu/basic_function/moe/test_npu_topk_routing_inputs.py)
```

The graph test compares dispatch outputs bit for bit and checks histograms against valid routed rows. Timings use NPU events over paired isolated graph replays. The `results` directory contains the recorded results as gzip-compressed JSON.

