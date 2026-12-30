# AscendOps routing and expert execution

The following checks use SGLang PRs [#61681](https://github.com/sgl-project/sglang/pull/61681), [#63242](https://github.com/sgl-project/sglang/pull/63242), [#63113](https://github.com/sgl-project/sglang/pull/63113) and [#63114](https://github.com/sgl-project/sglang/pull/63114). This directory contains the probe scripts, excerpts of their saved output and screenshots of those excerpts. Download this directory separately and set `PROBES` to its absolute path. Run the following from a clean SGLang checkout.

```bash
set -e
routing=e224c2062a710ae1b1712406a89f122922442ed2
gate=b1279cbbb259914ce8231b099e69c7a2bce0ec8e
adapter=c66178a1d9d5a3052f1ba07d30c426adf6c8f642
integration=f27fa780cfc1c1c163f02b814a7042bd7344c026
git fetch --no-tags https://github.com/sgl-project/sglang.git "$routing" "$gate" "$adapter" "$integration"
git switch -c ascend-review-combined "$gate"
git merge --no-edit --no-ff "$routing"
git merge --no-edit --no-ff "$adapter"
git merge --no-edit --no-ff "$integration"
git diff --check 60a088a3603a48600f3e48961ab4182fe9b5d9c7 HEAD
test "$(git rev-parse HEAD:python/sglang)" = 90c5d2d414b761dbf7d47ddd48697bd05dfdb0a0
```

## Single NPU

The device probes used one 32-core NPU, PyTorch 2.13, torch_npu, sgl-kernel-npu and DeepGEMM-Ascend `e6f54c1`. Use the [package and configuration in #63114](https://github.com/sgl-project/sglang/pull/63114#package-and-deployment). They use synthetic inputs and require no checkpoint. They do not launch an EP collective.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 python3 "$PROBES/boundary.py" full
python3 "$PROBES/graph.py"
```

- [Device output](device.txt) and [probe](boundary.py). The first two booleans after each row count mean multimodal metadata and prefill graph scope. The input IDs alternate between text and image in every boundary case. The script checks live routes and weights, out-of-range fallback, physical padding, direct slot identity, route mapping and routing call counts. The last three text calls and three mixed calls use the same ID tensor. Call counts are cumulative.
- [Replay output](replay.txt) and [probe](graph.py). Capture regular routing plus arch35 preparation once, then vary the image position and live rows in the same 128-row bucket. The last three lines report median synchronized wall time over 60 eager calls with precomputed logits. Graph scope forces both gates in the control. The graph itself is only replayed for correctness.
- [Unit test output](unit-tests.txt). The full checkout includes the three MoE files and the low-ratio attention file. The #63242, #63113 and #63114 standalone runs cover the three MoE files.

## CPU

In a separate Linux CPU environment with SGLang test dependencies, use the same checkout and run from its root.

```bash
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python3 "$PROBES/verify.py"
```

[CPU output](cpu.txt) and [probe](verify.py). The test uses a reference gate, the real layer configuration and route slot code, and a simulated expert operation. The expected scalar is `3 × 2.5 + 7 = 14.5`. Only the routed contribution receives the scale. The mask check instruments the number of host reads across two forwards.
