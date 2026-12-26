# Ascend 910C vision sharding and RMSNorm precision

[Previous SGLang revision](https://github.com/sgl-project/sglang/commit/95b69f7ac5cc5f60b37017557762bb2ef060b8bd) · [Updated revision](https://github.com/sgl-project/sglang/commit/dc2ed20d490ba7e0c2a13e7867b37c2b8533e76d) · [Vision operators](https://github.com/sgl-project/sgl-kernel-npu/commit/fed157c2912974e75ea77daa3ed01f8ab24f6b90)

## What changed

The eager sharding cutoff moves from 3,072 to 2,704 patches after resizing. On the fused path, TP2/4/8 can now distribute QKV, normalization, attention and MLP work on these grids. Native TP8 can split the attention queries. The smaller native TP2/4 thresholds remain unchanged. Head-parallel graph replay uses the same cutoff to decide when to keep full projection shapes. The small grids that showed [projection differences](https://github.com/AkiYangDev/sglang/tree/b0c67e5cd5fa9d17c4a7abbbd8d5c18f3b96f287/native-grids) stay below it.

## Latency

Median milliseconds from JPEG bytes to synchronized visual embeddings, one request at a time on Ascend 910C. Each cell shows previous → updated. Five affected grids and five controls were tested in each configuration. The maximum absolute change in control P50 was 0.39 ms.

| Grid | Fused TP2 | Fused TP4 | Fused TP8 | Native TP8 |
| --- | ---: | ---: | ---: | ---: |
| 52 × 52 | 35.93 → 32.23 | 35.62 → 31.73 | 36.11 → 32.10 | 43.75 → 36.52 |
| 53 × 53 | 37.48 → 31.93 | 37.34 → 31.03 | 37.97 → 31.33 | 45.78 → 36.25 |
| 54 × 54 | 40.67 → 32.14 | 40.51 → 32.13 | 41.11 → 32.67 | 48.92 → 37.50 |
| 55 × 55 | 43.06 → 31.97 | 42.89 → 32.76 | 43.66 → 33.37 | 51.02 → 37.72 |
| 48 × 63 | 42.58 → 32.24 | 42.36 → 32.29 | 42.88 → 32.68 | 50.69 → 37.39 |

DeepSeek V4.1 Flash 1214 BF16 vision and aligner weights, CANN 9.3.0.P253 B200, PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. A distributed vision harness with HCCL and Gloo invoked NPU image preprocessing and the parallel encoder. It excluded transport, text generation and embedding hits. Each JPEG was encoded at quality 91 from the same photo resized to 14 pixels per grid unit.

[Samples](samples.csv) include two warmups per arm, followed by 20 calls per arm on each affected grid or six on each control. Each process alternated the implementations in ABBA order using shared weights. A barrier and device synchronization preceded timing and a device synchronization ended it. Arm 0 is the previous revision, arm 1 the update. The table uses rank 0, with graphs disabled. All 6,600 per-rank outputs matched the corresponding previous output with `torch.equal`.

A [second TP8 device group](second-group.csv) used another placement on the same server, with 12 samples per arm on affected grids and four on controls. All 3,200 per-rank outputs matched. On the five affected grids P50 fell by 16.8–25.9% with native blocks and 7.7–20.8% with fused blocks.

[Graph checks](graphs.csv) used four slots with the fused path. Ten calls each on 52 × 52, 55 × 55, 48 × 63 and 51 × 53 covered warmup, capture and replay. All 560 per-rank checks matched the previous eager output. The last grid is one patch below the cutoff and remains local at TP2. Graph counts in the log include sharded captures only.

## TP4 trace at 55 × 55

[Device trace summary](profile.csv) from three synchronized torch_npu Level 1 windows per arm on rank 0. Images were already preprocessed. Values are medians of per-window sums. Device activity can overlap. Request latency above was measured separately without profiling.

| Task | Previous (ms) | Updated (ms) |
| --- | ---: | ---: |
| FusedInferAttentionScore, 32 calls | 21.40 | 6.07 |
| QKV and MLP, 96 projections | 10.54 | 3.76 |
| Fused residual add and RMSNorm, 64 calls | 1.55 | 0.92 |
| Collectives | 0 | 6.67 |

## Where generic RMSNorm differs

[Per-layer comparisons](norm.csv) cover 32 pairs of block normalizations and the final normalization on four real inputs. The two ranks returned the same diagnostics. Counts below use one copy. Each operator received the same original residual. The custom residual add used a zero branch to isolate normalization.

For an FP32 matrix `a` converted from BF16 with width 1,024, compare these two ways of computing the scale. The weight and epsilon are shared.

```python
square = a.square()
native = torch.rsqrt(square.mean(-1, keepdim=True) + eps)
grouped = square.reshape(-1, 16, 64).mean(1).mean(-1, keepdim=True)
replay = torch.rsqrt(grouped + eps)
```

* Across 714,285 rows, 73,109 means and 33,422 inverse RMS values differed. Of 731,427,840 BF16 output values, 605 changed with direct FP32 `npu_rms_norm`.
* The two-stage mean reproduced every returned CANN inverse RMS and every output. Multiplying by the returned scale and weight reproduced the FP32 result exactly. Squaring and the independent reciprocal-of-square-root check also matched. This is an empirical reproduction of rounding on this stack. It does not establish the internal implementation of CANN.
* [Controls](controls.csv) include constant rows, a single nonzero element, random BF16 data and three first-layer inputs. The two-stage replay matched the returned scale. Using the opposite reduction order did not give the same result on general inputs.
* The existing `add_rmsnorm` in sgl-kernel-npu #1291 matched the original native BF16 result in every comparison. The updated SGLang code retains it. No new operator or precision tolerance is necessary.

Run `python verify.py` alongside the CSV files to validate the counts and recalculate medians.
