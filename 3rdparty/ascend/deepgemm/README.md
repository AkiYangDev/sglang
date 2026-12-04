# DeepGEMM-Ascend Prefill Shared Expert

The dedicated DeepGEMM Prefill path fuses the single replicated MXFP8 shared expert into MegaMoE. It requires a rebuilt DeepGEMM-Ascend extension and its matching device headers. Run the following in an Ascend build environment with PyTorch, torch-npu and CANN configured.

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

Add these arguments to your DeepSeek V4.1 Flash PD Prefill worker command. Use one Ascend 950 node with eight NPUs, eager Prefill and static expert placement. Leave PP, CP, speculative decoding, role switching, EPLB, single-batch overlap and two-batch overlap at their defaults.

```bash
--disaggregation-mode prefill \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm"}'
```

The regular overlap scheduler can run with the fused Shared Expert. Add `--disable-overlap-schedule` for a synchronous comparison. Device checks so far cover CANN 9.3.0-beta.1 and the Prefill worker.
