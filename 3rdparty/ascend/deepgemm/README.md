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

Use the following arguments on a supported DeepSeek V4.1 Flash 8-NPU Prefill worker. The DeepGEMM Prefill provider requires eager execution. The regular overlap scheduler can run with the fused Shared Expert. Single-batch and two-batch overlap must be disabled.

```bash
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm"}'
```

The checkpoint's router and top-k selector produce the routing inputs. Device checks so far cover CANN 9.3.0-beta.1.

Add `--disable-overlap-schedule` to run synchronously.
