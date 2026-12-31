# NPU plain softmax Top-K scaling

One Ascend 950DT, CANN 9.3.0.P250, PyTorch 2.13.0+cpu, torch-npu 2.13.0.post1. The first two imports of the routing code below use the same installed NPU operators. Run from an SGLang checkout containing both commits in a configured Ascend environment.

```bash
git checkout --detach fd354b267d9ff1889e781f3091038552ce1aca66
D=$(mktemp -d)
git show b57aaa8a164e55cb1c982896d6b3d7ac356f7f20:python/sglang/srt/hardware_backend/npu/moe/topk.py > "$D/pre_topk.py"
# Copy softmax_probe.py from this evidence branch to $D.
export PYTHONPATH="$PWD/python:$D:$PYTHONPATH"
python3 "$D/softmax_probe.py"
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py
```

The numerical probe intercepts the finalization step to inspect the real operator outputs before expert remapping. The FP32 reference applies softmax over 64 logits, takes two experts, optionally renormalizes their weights and applies the requested factor. Errors are maximum absolute differences across all rows and selected experts.

The first pytest failure in `pytest.log` is intentional. The new regression with the old implementation selected the wrong operator and tried to run an NPU-only operator on a CPU test tensor. The numerical check in `probe.log` independently demonstrates the missing scale on hardware. The next three runs use the fix alone (`fd354b267d9ff1889e781f3091038552ce1aca66`), the MegaMoE integration alone (`1743752499a1da902db8f5149f5a5958f7853d6f`), and the latter with the two files restored from the fix (tree identical to `b1ed2e075da95e96a53fce12a8f495da67c556d4`). The three-file command loads the attention dependencies before the Top-K test's module stubs. The terminal screenshot was captured after the run from the saved logs.
