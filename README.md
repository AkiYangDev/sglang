# DeepGEMM MegaMoE checks for [SGLang #63114](https://github.com/sgl-project/sglang/pull/63114)

[Code at 84d96591](https://github.com/sgl-project/sglang/commit/84d96591916081b1722c7eebfcebe3a50ee19546) · [Provider internals and package requirements](provider.md) · [Five-PR GPQA Diamond run](https://github.com/AkiYangDev/sglang/blob/43dd0db0a4a929ae948ce6378960f70c1e50fb83/README.md)

## Standalone EP8 check

The [EP8 script](ep.py) uses [synthetic projections](proj.py), injected SGLang scheduling and parallel metadata, and actual HCCL and NPU operations on eight 28-core 950DT NPUs. It exercises the post-load hook, empty and uneven ranks, route copies and direct writes. The two capacities are measured in rows per rank. The deliberate expert ID offset checks that the reference can detect a routing error.

![Console showing the 32 and 640 row checks](ep8.png)

[Original EP8 log](ep.log). The console screenshots in this directory show commands reading the stored logs. The files include warnings from the test environment.

To repeat in a fresh container, use the SGLang source at 84d96591 in /tmp/suite, the sgl-kernel-npu [#1404](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) bindings at 8d622a2a, DeepGEMM-Ascend ee7cdcca806a, CANN 9.3.0.P250 and PyTorch 2.13. Run from this directory. The probe asserts the source path and core count. The UBMEM network layer is host-specific.

```bash
export PYTHONPATH="/tmp/suite/python:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2
export DG_EP8_NETWORK_LAYER_INDEX=0
CAP=32 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=8192 torchrun --standalone --nproc-per-node=8 ep.py
CAP=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=0 torchrun --standalone --nproc-per-node=8 ep.py
```

## Loader and unit tests

The [loader probe](probe.py) checks dispatcher construction with injected EP metadata on one device. Run `python probe.py new` in the same environment. The CANN cases check construction only. The 54-test runs used the standalone PR. The 57-test runs used the five-PR integration (tree 85150909). The additional 61 CPU tests cover model and MoE behavior.

![Console showing loader choices and test totals](loader.png)

[CPU output](cpu.log) · [NPU output](npu.log)

## Historical results

[Previous accuracy tests and screenshots](accuracy-history.md) · [Benchmark methodology, throughput, memory and profiles](performance.md)

Each section names the tested revision or its benchmark checkout. Figures from different checkouts cannot establish the performance of 84d96591.
