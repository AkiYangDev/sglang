# Fusing residual addition and RMS normalization on Ascend 910C

The two arms compare [SGLang f18b40b9d3](https://github.com/AkiYangDev/sglang/commit/f18b40b9d341235f848c8e79b4846729b37c20ae) with [SGLang 497c17a173](https://github.com/AkiYangDev/sglang/commit/497c17a173058cfca62766c84a35587d12700166) on the same runtime, with [sgl-kernel-npu 7345c852](https://github.com/AkiYangDev/sgl-kernel-npu/commit/7345c852b5e13de6a8deeeaff1d0c97f7439fdf3) loaded in both arms. The previous blocks still call the separate kernels. The candidate calls `multimodal.add_rmsnorm` once per residual update. Timings isolate the change to the execution path.

## Measurement

- CANN 9.3.0.P250 B221, PyTorch 2.15.0, torch_npu 2.15.0.dev20261120. The test used source overlays, C++20 Triton launchers and 266 DeepSeek-V4.1-Flash-1214 vision tensors.
- Each group processed one request at a time. Images were already in memory. Timing includes image processing, NPU preprocessing, the vision tower, alignment, packing and synchronization. No embedding reuse, text generation or serving queue. Both arms used BF16 vision block fusion.
- TP1 ran eagerly with six warmups per arm, then 28 or 10 calls per arm. The [TP1 samples](tp1.csv) exclude the unfused reference, which was used only for correctness. Both timed arms used fused blocks.
- TP2, TP4 and TP8 used two graph slots per rank. Each arm had an initial correctness call and eight warmups, followed by 14 or six calls per input. See [all rank samples](samples.csv), [warmup calls](warmup.csv) and [rank 0 medians](rank0.csv). Each timing series used ABBA order. Per-stage medians need not sum to the median total.
- TP1 matched native embeddings on all ten inputs. The distributed checks compared both arms with zero tolerance on each rank. They covered 13 inputs at each parallel size, including asymmetric embedding misses and recovery from a dropped execution graph on one rank. Rank 0 emitted the summary. Device synchronization and cross-rank barriers preceded the timers.

## Profiling

[Operator times](operators.csv) come from three separate profiled windows per arm on TP4 rank 0 for the 574 × 424 JPEG with prepared inputs. The existing marker names `native_0_*` and `native_1_*` denote the previous and updated fused paths. Device times group tasks by start time in each window. The sums omit communication and can overlap other work. They are different from the unprofiled latency samples.

Run `python3 verify.py` to recompute all 49 rank 0 latency comparisons and the normalization task sums. Both arms have 32 attention calls. The first standalone mean remains in both sums.

[Earlier measurements of native projection sharding](native-history.md) are kept separately because they used other revisions and settings.
