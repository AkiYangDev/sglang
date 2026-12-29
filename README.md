# EP8 correctness check for SGLang #61681

[PR revision 572e071a](https://github.com/sgl-project/sglang/commit/572e071a46e1921da25f1e06bb8caeb9607b49e1) · [Test script](ep8.py) · [Selected terminal output](results.txt)

This check needs eight Ascend 950 devices on one host. It runs real MegaGate, the AscendOps fused dispatcher, weight packing and MegaMoE with HCCL. A Gloo group coordinates buffer reuse. The script supplies the runtime configuration, DP row counts, input tensors and synthetic weights. No model checkpoint or serving process is required.

## Run

Use an initialized CANN environment with a checkout of the PR at `572e071a`. Run from the SGLang checkout root with `ep8.py` available in the current directory. The run recorded here used the December 28 Ascend 950 image, CANN 9.3.0.P250, 32 AI cores per device and PyTorch 2.13.0. The image's SGLang tree at `9a3e407e21` was overlaid with the PR changes, retaining the image's other model changes. No changes from #62413 were included.

The [ARM64 build](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79/wheels) used [DeepGEMM-Ascend e6f54c1](https://github.com/AkiYangDev/DeepGEMM-Ascend/tree/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3). Both the Python wrapper and its native extension must accept `shared_routed_post_scale`. The script prints the imported `deep_gemm` path and version on startup.

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=240 HCCL_EXEC_TIMEOUT=68
torchrun --standalone --nproc-per-node=8 ep8.py
```

## Read the output

Check that torchrun exits successfully and rank 0 prints both `BF16 exact PASS` lines. Each rank compares its own output with zero absolute and relative tolerance before the barrier. Rank 0 prints the result after the barrier.

| Case | Input rows in rank order | What the check exercises |
| --- | --- | --- |
| Linked gate and experts | 257 on every rank | Compare selected scores and normalized weights with a CPU reference, then pass MegaGate outputs through the dispatcher into MegaMoE. |
| Uneven prefill | 4097, 4096, 1025, 1, **0**, 33, 257, 2048 | Use controlled routes and a 4,096-row workspace. Rank 0 needs a second tile. Rank 4 has one reserved DP slot but no input rows. It joins both collectives and returns an empty tensor. |

The harness sets the **per-rank** prefill chunk to 8,192 rows. The `DP bounds` line shows the padded counts supplied to the dispatcher. The `BF16 exact PASS` line shows actual input counts. The tiled case deliberately separates these values.

The reference uses a 5,120-wide input, a 2,304-wide FFN, 384 routed experts, Top-K 6 and one shared expert. Each projection reads only the first input column. The down projection scales each routed contribution by 2 raised to the negative owner rank. The CPU calculation rounds the routed sum to BF16, applies the factor 1.5, adds the shared output and rounds to BF16 again. This isolates routing, scaling, packing and collective behavior. It does not measure model accuracy or throughput.
