# DS1214 multi-image encoding on Ascend

[PR #59860](https://github.com/sgl-project/sglang/pull/59860) before (`83f018ddc6`) and after (`d2050fbe03`) on SGLang `eb5e1dfe32`. This follow-up compares the two SGLang revisions only. The parent directory contains the earlier comparison with main and vLLM Ascend.

## Reading the results

- [samples.csv](samples.csv) contains 720 unprofiled calls. The suffix 0 means before and 1 means after. The native path uses BF16 blocks. The fused path sets `SGLANG_NPU_VIT_FUSION=1` with the operators from [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291).
- [windows.csv](windows.csv) contains 36 separate torch_npu profiler regions. Each region covers one fused request. Compute counts include tasks overlapping the region. The union merges overlapping compute intervals and clips them to the region. FIA counts FusedInferAttentionScore. The profiler adds overhead, so use the samples for elapsed time.
- [summary.json](summary.json) gives medians. Timing arrays contain preparation, encoding through synchronization, and total milliseconds. Profile arrays contain wall ms, compute union ms, compute count, FIA count and ReduceMean count.

## Setup

One logical Ascend device, one request at a time, graph capacity zero, NPU preprocessing enabled. CANN 9.3.0 B116 on 910C and 9.3.0.P250 B221 on 950DT. Both revisions used the same DeepSeek-V4.1-Flash-1214 vision weights within each platform.

The timer starts with in-memory JPEG bytes before `process_mm_data_async` and stops after `get_image_feature` and NPU synchronization. The intermediate timestamp has no device barrier. For each path, two warmup rounds of before/after/after/before were followed by ten timed rounds in the same order, giving 20 measured calls per revision.

The small inputs alternate a 574 × 424 cat and a 424 × 574 dog, starting with the cat. Single, pair, triple and five indicate the image count. Large is a 2400 × 1700 JPEG. Mixed uses the large image, the dog and the wide image. Single, large and mixed serve as fused controls. The language model was excluded.
