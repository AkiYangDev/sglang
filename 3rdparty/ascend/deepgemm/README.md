# DeepGEMM-Ascend Shared Expert

DeepGEMM can fuse the single replicated MXFP8 shared expert into MegaMoE on Prefill and target Decode workers. The fusion requires a rebuilt DeepGEMM-Ascend extension and its matching device headers. Run the following in an Ascend build environment with PyTorch, torch-npu and CANN configured.

```bash
patch_dir=$(mktemp -d)
patch_ref=caba85df56cd583507adbe2ed346e6dffe41bc75
patch_url="https://raw.githubusercontent.com/AkiYangDev/sglang/$patch_ref/3rdparty/ascend/deepgemm"
curl -fLsS "$patch_url/late-weight-dense.patch" -o "$patch_dir/late-weight-dense.patch"
curl -fLsS "$patch_url/prefill-fusions.patch" -o "$patch_dir/prefill-fusions.patch"

git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend
git checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git submodule update --init --recursive
git apply "$patch_dir/late-weight-dense.patch"
git apply --include='*/mega_moe.hpp' --include='deep_gemm/mega/inference.py' "$patch_dir/prefill-fusions.patch"
python -m pip install --no-build-isolation .
```

`late-weight-dense.patch` provides the routed numerics used by the comparison. The second command selects the shared-expert changes from the archived vendor patch. Existing builds with the routed patch already applied can start from that command and rebuild.

## Prefill

Add these arguments to your DeepSeek V4.1 Flash PD Prefill worker command. Use one Ascend 950 node with eight NPUs, eager Prefill and static expert placement. Leave PP, CP, speculative decoding, role switching, EPLB, single-batch overlap and two-batch overlap at their defaults.

```bash
--disaggregation-mode prefill \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm"}'
```

The regular overlap scheduler can run with the fused Shared Expert. Add `--disable-overlap-schedule` for a synchronous comparison.

## Decode

The Ascend 950DT configuration uses torch-npu 2.13 and the CANN 9.3.0 build
of the mHC extension (`sgl_cann_recipes_infer.npu_hc_pre_v2`). On V4.1
Flash the Decode graph uses the V4.1 attention metadata producer for each
capture shape. Device validation used CANN 9.3.0-beta.1.

Export the environment variable before launching every rank of the Decode worker. Add the following arguments to the DeepSeek V4.1 Flash PD Decode command. This example uses eight NPUs and inherits the DeepGEMM Decode requirements of matching TP/DP/EP rank order, PP1/CP1, fixed worker roles and static expert placement. The same settings also support TP32/DP32/EP32. When using DSpark, keep the draft on CANN as shown below.

```bash
export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
```

```bash
--disaggregation-mode decode \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
```

With DSpark, also pass the draft provider and modes.

```bash
--speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency","fused_op_provider":"cann"}'
```

A DeepGEMM Decode worker uses one symmetric EP buffer for the shared expert across its low-latency and regular MegaMoE calls. The environment variable defaults to `0`, which keeps routed-only DeepGEMM on Decode. Prefill-only fusion is enabled by the Prefill configuration above.
