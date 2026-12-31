# DSPARK DeepGEMM allocation checks

The parent is `c2211d31b4940fa0de27f39ed004a53754c0f26d` and the follow-up is `779d3a37e7570515db779ea80957a1d406dd9a0f`. The parent and follow-up ran on two separate hosts of the same type. Compare allocation sizes and BF16 values only.

On one host with eight idle 28-core 950DT devices per run, EP8, CANN 9.3.0.P250, Linux aarch64, torch 2.13.0, torch-npu 2.13.0.post1 and [DeepGEMM-Ascend ee7cdcca806a](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/751d5e07a99de3cc7e15dc1653dcfcf7072119bf/wheels). The Python dependency warning concerns unused DSL attention operators. The scripts inject scheduler metadata and parallel settings, use synthetic weights and run actual NPU kernels. No serving speed or GPQA measurement is inferred. Screenshots show Windows Terminal or console commands reading the stored logs.

Use a checkout of the indicated SGLang commit and set PROBES to this directory. The worker checks the import path used in the validation container. Set the checkout path to /tmp/suite, or update that assertion to match your local path. Network layer 0 is specific to the test hosts.

```bash
export PYTHONPATH="$PWD/python:$PROBES:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1 DG_EP8_NETWORK_LAYER_INDEX=0
# On the parent checkout
EXPECT_REUSE=0 torchrun --standalone --nproc-per-node=8 "$PROBES/workspace.py"
# On the follow-up checkout
EXPECT_REUSE=1 torchrun --standalone --nproc-per-node=8 "$PROBES/workspace.py"
```

The probe calls the SGLang registration helper on the target and draft. It checks separate view identities, storage pointers and buffer sizes, then alternates 48 eager calls with route copies and direct writes. It repeats the sequence with and without Hash layers. The inputs use per-expert output columns, distinct gate and up lanes and non-unit MX scales. The only expected storage alias on these two layouts is Hash with the follow-up.

## Deliberately bypassing the guard

`fresh.py` calls the kernel provider directly on a new set of allocations for every policy, without going through the borrowing helper. It compares independent buffers with forced aliasing. The first error count is against the BF16 reference and the second is against the independent run. The mixed-mode case is a negative control. Under the default automatic policy this build selects low latency for both 128-row layouts. The earlier diagnostic commit `23f5f3c6` printed by these logs has exactly the same git tree as the follow-up, `984ca87f997c3ae5c97533545096bb9fb3cb03c3`.

```bash
torchrun --standalone --nproc-per-node=8 "$PROBES/fresh.py"
```

Two exploratory runs used 24 calls per pass. `modes.py` ran independent first, `reverse.py` ran borrowed first. Both changed mode on live buffers between policies. The initial mixed-mode run in reverse order mismatched 163 elements with borrowing and zero without. The later auto case in that run mismatched 1,116 and 2 respectively after the switch from General. Use the fresh allocations in `fresh.log` to isolate policies. Counts can vary from run to run.

## Unit commands

```bash
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/npu/moe/test_{ascend_ops,a5_megamoe_workspace,npu_topk}.py

# Additional CPU suites on #63114
python3 -m pytest -q --disable-warnings --tb=short --confcutdir=test/registered/unit \
  test/registered/unit/models/test_deepseek_v4_shared_expert_fusion.py \
  test/registered/unit/layers/moe/test_{mega_moe_deepgemm_api,mega_moe_dsv4_router,aiter_megamoe_rank_sync}.py
```
