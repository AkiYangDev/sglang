# Experimental Ascend Prefill fusions

Enabling either option requires a rebuilt DeepGEMM-Ascend extension and its matching device headers. The routed-only path retains its existing ABI. The vendor patches are available from a pinned SGLang commit. Run the following in an Ascend build environment with PyTorch, torch-npu and CANN configured.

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
git apply "$patch_dir/prefill-fusions.patch"
python -m pip install --no-build-isolation .
```

`late-weight-dense.patch` provides the routed numerics used by the comparison. Existing builds with this patch already applied only need the second patch and rebuild.

On an existing supported DeepSeek V4.1 Flash 8-NPU eager Prefill launch, the two options can be enabled independently:

```bash
--moe-a2a-backend ascend_ops \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm","deepgemm_shared_expert":true,"deepgemm_mega_gate":true}'
```

The shared path packs the single replicated MXFP8 expert and combines it inside MegaMoE. MegaGate consumes the model's BF16 router logits and writes physical IDs and normalized weights into the existing EP buffer. Learned routing uses the FP32 sqrt-softplus evaluation order of the native Ascend 950 gate before bias and top-k. Hash routing uses the checkpoint's expert IDs. Both options default to false. Device checks so far cover CANN 9.3.0-beta.1.
