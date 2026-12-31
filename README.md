# MegaMoE EP8 workspace measurements

This directory records two single-host experiments with [DeepGEMM-Ascend c2533c3](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c2533c3152e53f99545efe9d08ddeb691148bb4e). The same full build was used for both arms. Its wheel SHA256 is `fa1d93b553faa15faffd155df5b5d4f07fbec285b91ee9a22eb59ecb48d08d21`. The operator shape follows Flash 1214 with 384 routed experts, one shared expert, Top-K 6, H 5120, intermediate 2304 and post-scale 1.5. The test uses synthetic weights with a closed-form BF16 reference.

## Recompute

Run `python3 report.py` here. The [summary](summary.txt) is generated from [32-core Prefill](p48a.log) and [28-core graph replay](d48a.log). The logs retain numeric pairs and validation markers. Import warnings and local paths were removed. Each time is in milliseconds per call. Delta is the median of matched relative differences. Brackets contain a 95% paired bootstrap interval over rounds within one service-free run. They do not measure variance across new jobs.

## Repeat on an idle eight-device host

Use the full build of the commit above in an Ascend environment. The measured environment used PyTorch 2.13, torch_npu 2.13 and CANN 9.3.0.P250. From a checkout with the pinned submodules populated, build and install in a dedicated environment.

```bash
DG_BUILD_FULL=1 python3 setup.py bdist_wheel
python3 -m pip install --no-deps --force-reinstall dist/deep_gemm-*.whl
```

From this evidence directory, run the matching test on each host. The harness is reformatted and combines the original Decode script with its driver. The projection and reference helpers come from the repository's EP8 shared-expert test.

```bash
export HCCL_OP_EXPANSION_MODE=AIV HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=2 TORCH_USE_RTLD_GLOBAL=1
# 32-core host
torchrun --standalone --nproc-per-node=8 compare.py prefill
# 28-core host
torchrun --standalone --nproc-per-node=8 compare.py decode
```

Each run should end with DONE. The 32-core test compares forced general Combine on a default allocation with HT-only storage. It also interleaves 128-row views, uneven inputs and idle ranks. The 28-core test alternates 8192-row HT-only and 128-row LL workspaces, then compares the default 8192-row HT buffer against each in separate graph replays. Case 0 denotes just one active rank with one row.

Each pair reverses order on alternating rounds. Timing uses rank 0 NPU Events around three eager invocations or eight graph replays of eight invocations each. We reuse packed weights and fixed inputs. These are warmed microbenchmarks, with no claim about cache-cold performance, full-model accuracy or serving throughput. Workspace sizes count the registered tensor, excluding the model, KV cache and any allocator reserve.

