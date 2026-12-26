# DeepSeek V4.1 on Ascend 950, eight 32-core devices

[Download the four MindStudio traces](ascend950-ep8-368067ad.zip). Extract and import one rank at a time, for example `tiled/rank4`. Each directory contains the original trace_view.json, kernel_details.csv and op_statistic.csv. The screenshots show the Operator panel. The file browser is outside the captured area.

The operator harness uses synthetic weights, real HCCL and NPU kernels, and a minimal runtime context. It checks BF16 outputs against a CPU reference before and after 10 recorded steps per rank. The profiler reported a stop during recording. All four traces contain the 10 expected step markers. These measurements cover individual device tasks.

Use [SGLang 368067ad](https://github.com/AkiYangDev/sglang/commit/368067ad31e39db5ccdbb50fc11a00968b7d415b) and [DeepGEMM e6f54c1](https://github.com/AkiYangDev/DeepGEMM-Ascend/releases/tag/ep8-e6f54c1-torch2.13) with CANN 9.3.0.P250, torch 2.13 and torch-npu 2.13.0.post1. Run from a writable directory with eight available devices. The attached script uses relative output paths and includes the CPU reference inline.

    PROFILE=1 torchrun --standalone --nproc-per-node=8 profile_ep8.py

Look for BF16 exact PASS and PROFILE PASS for both decode and tiled.

- [257 rows per rank, rank 0](ep368decoderank0.png)
- [4097 rows, rank 0](ep368tiledrank0.png)
- [Zero rows, rank 4](ep368tiledrank4.png)
