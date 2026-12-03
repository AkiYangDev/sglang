# Experimental Ascend Prefill fusions

The two optional paths require a rebuilt DeepGEMM-Ascend extension and its matching device headers. The routed-only path retains its existing ABI. In an Ascend build environment with PyTorch, torch-npu and CANN configured, use a fresh checkout:

```bash
sglang_root=$(git rev-parse --show-toplevel)
git clone --recurse-submodules https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend
git checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git submodule update --init --recursive
git apply "$sglang_root/3rdparty/ascend/deepgemm/late-weight-dense.patch"
git apply "$sglang_root/3rdparty/ascend/deepgemm/prefill-fusions.patch"
python -m pip install --no-build-isolation .
```

`late-weight-dense.patch` provides the routed numerics used by the comparison. Existing builds with this patch already applied only need the second patch and rebuild.

On an existing supported DeepSeek V4.1 Flash 8-NPU eager Prefill launch, the two options can be enabled independently:

```bash
--moe-a2a-backend ascend_ops \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm","deepgemm_shared_expert":true,"deepgemm_mega_gate":true}'
```

The shared path packs the single replicated MXFP8 expert and combines it inside MegaMoE. On hash-routed layers, the gate path retains the model's BF16 router projection, takes the checkpoint's expert IDs, and writes mapped IDs and normalized weights into the existing EP buffer. Learned routing uses the native selector. In a cached 4K replay, the experimental full MegaGate selector changed two expert sets on the same inputs. Both options default to false. Device checks so far cover CANN 9.3.0-beta.1.
