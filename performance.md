# Earlier serving benchmarks and profiles for [SGLang #63114](https://github.com/sgl-project/sglang/pull/63114)

These measurements predate 84d96591. The first comparison changes the number of prefill launches. The provider comparison holds the router fixed in the first and third columns of results. The traces were collected in a separate profiling run.

### Single-launch prefill

The scheduler still controls chunked prefill. With attention DP8, `--chunked-prefill-size 65536` gives 8,192 rows per rank. The adapter issues one collective for a 4,097-row step, including on idle ranks. Removing the second launch increases registered workspace from 950 MiB to 1,620 MiB per rank on the EP8 Flash configuration. Size the KV pool accordingly. For 32K per-rank prefill with resident Engram tables on Flash 1214, see #63338 for the separate change that bounds memory during local lookup and gating. Dedicated decode workers with a fixed request limit can keep a smaller workspace.

### Five-PR comparison on eight 32-core 950DT NPUs

The baseline uses #63113 `c66178a1` and #63114 `15a634d4` (runtime `082dd43c`). The single-launch version uses `3e229b02` and `57193323` (runtime `0e3d3f05`). Both include the same #61681, #63242 and #63338 changes. Both use Flash 1214, resident Engram, TP8, attention DP8, EP8, MegaGate, DeepGEMM-Ascend `e6f54c1` and no speculation.

**Mixed serving.** The server allowed 8,192 local prefill rows, 128 active requests and 2,228,224 KV tokens. Decode used full NPU graphs. Each version completed 2,688 requests with zero prefix hits. The table compares median whole-wave throughput over seven measured rounds, first on a fresh server and then after a cache flush. Single-token runs report input tok/s. Longer runs report output tok/s including time to first token.

| Input / output × concurrency | First pass, tiled → single (tok/s) | Change | Replay change |
| --- | ---: | ---: | ---: |
| 4,096 / 1 × 8 | 50,433 → 50,151 | −0.56% | +0.60% |
| 4,097 / 1 × 8 | 35,674 → 47,819 | +34.04% | +35.35% |
| 8,192 / 1 × 8 | 45,120 → 52,224 | +15.75% | +16.09% |
| Uneven / 1 × 7 | 18,352 → 20,890 | +13.83% | +14.60% |
| 128 / 32 × 1 | 51.42 → 51.12 | −0.58% | −5.97% |
| 256 / 64 × 8 | 367.61 → 376.36 | +2.38% | −3.53% |
| 64 / 64 × 128 | 4,239 → 4,123 | −2.74% | −0.12% |

The largest gains were at the first step size above the old tile boundary. Generation results vary. At concurrency one, median TPOT went from 14.256 to 13.938 ms on the first pass and from 13.731 to 14.589 ms on replay. At concurrency 128, some waves spent over 14 s waiting for the first token. The data retain those waves.

**Decode isolation.** On eight 32-core 950DT NPUs, the synthetic MegaMoE graph took 139.76 → 139.22 µs per call at one row per rank and 522.55 → 520.84 µs at 16 rows. With only rank 0 active, it took 68.78 → 69.65 µs. All synthetic outputs matched the BF16 reference.

A separate instrumented Flash 1214 server alternated two decode graphs in the same workers. Only the workspace capacity changed (4,096 → 8,192). Each load used 12 matched pairs with alternating order, equal prompts and zero cache hits. The table gives the median within-pair change and a 95% paired bootstrap interval. Positive numbers mean higher latency.

| Concurrency | Client TPOT change | Mean rank 0 graph time change |
| ---: | ---: | ---: |
| 1 | +0.60% [−0.61, +2.03] | +1.01% [−0.71, +4.44] |
| 8 | +0.72% [−0.21, +2.46] | +1.28% [−0.61, +3.44] |
| 128 | +0.14% [−4.26, +0.75] | −0.01% [−0.30, +0.54] |

The 6.25% single-request TPOT increase seen on the separate-server replay did not reproduce under this control. Small regressions remain possible. At concurrency 128, dynamic batching changed some generated sequences. This timing exercise does not establish numerical equivalence.

**Scope.** No URMA channels were prepared on this 32-core EP8 host. Both capacities used [general Combine](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/jit_kernels/mega_moe.hpp#L39-L59). On 28-core EP8, expanding a mixed worker beyond 4,096 can switch MTE from low latency to general Combine and slow small decode batches. The 32-core results do not cover that switch. A fixed-role decode worker with a request limit can retain a smaller buffer.

**Long-context prefill.** Each run completed 1,664 requests with 126,976 cached tokens, 4,096 new tokens and one output token per request. The server processes up to 32,768 new tokens per rank per step. DP0 measures ten consecutive full intervals with requests queued, after five warm-up steps. The client rate includes the entire request window. Both rates are new tokens/s per card.

| Clients per rank | DP0 tiled → single | Change | Client tiled → single | Change |
| --- | ---: | ---: | ---: | ---: |
| 48 | 16,039.16 → 13,808.10 | -13.91% | 9,141.72 → 9,609.15 | +5.11% |
| 112 | 15,936.97 → 18,638.30 | +16.95% | 9,996.63 → 10,258.06 | +2.62% |

The first single-launch DP0 window included an 8.146 s step when DP2 only had six requests. The tiled server also had a 17.435 s step outside its selected window. For the second pair we reversed launch order and increased client concurrency to keep all ranks supplied. All eight ranks processed the full 327,680 new tokens each over both ten-interval windows. The scheduler rate excludes startup and drain. Comparing the whole client window gives a smaller gain. This reproduces a DeepInfer-style workload through SGLang HTTP.

Terminal replay of the second pair. The commands select the same fields from the [tiled](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/tiled-repeat.json) and [single-launch](https://github.com/AkiYangDev/sglang/blob/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/single-repeat.json) measurements.

![Second prefill pair with throughput and failure counts](https://raw.githubusercontent.com/AkiYangDev/sglang/77b120f4c22666b82c03fa3d21dd662954d8dfee/checks/repeat.png)

[Launch and measurement commands](https://github.com/AkiYangDev/sglang/tree/a5000cb416abfa904cc27c0afcd31ce889782b64) · [All mixed waves](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/mixed.csv) · [Paired decode measurements](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/decode-pairs.csv) · [First pair, tiled](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/tiled.json) · [First pair, single launch](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/single.json)

### Earlier provider comparison on eight NPUs

DeepSeek V4.1 Flash-1214, TP8, EP8, attention DP8, CANN 9.3.0.P250, PyTorch 2.13.0, DeepGEMM `e6f54c1`. Both phases used `fused_op`. Prefill ran eagerly with a 1,024-token chunk and decode used full graphs. Each cell covers 12 matching batches of 16 random prompts, no cache hits, no retractions and no failures. Rates are total tokens divided by summed batch times. Profiling ran separately.

| Input / output | Metric | Main CANN | CANN + MegaGate | DeepGEMM + regular router | DeepGEMM + MegaGate |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 / 128 | Output tok/s | 767.68 | 761.51 | 866.15 | 899.57 |
| 256 / 1 | Input tok/s | 5,278.51 | 5,955.82 | 6,681.45 | 6,635.36 |
| 2,048 / 1 | Input tok/s | 6,246.43 | 6,900.81 | 7,393.42 | 8,025.65 |

At 256/128, switching the provider with the regular router raised output throughput by **12.83%**. Enabling both options increased throughput by **17.18%** over main. The 256/1 results favor the regular router with DeepGEMM. Each configuration had one service start.

Main was `efb13ec7`, routing was `88094dcc`, and integration was `77bf610f`. DeepGEMM used adapter `d5a3018a` with the regular router and `149e54a8` with MegaGate. The adapter difference affects multi-tile synchronization only. Each rank handled at most 128 prefill rows per step, so no tile barrier ran. These measurements predate the latest host-side changes.

[Commands, raw terminal output and analysis](https://github.com/AkiYangDev/sglang/issues/105) · [Requests](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/requests.csv) · [All ranks](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/operators.csv)

### MindStudio Insight

The first two configurations use **the same regular router**. The last configuration also enables MegaGate. Times cover the interval from the end of RmsNorm to the start of MhcPost on the same stream, including waits. The highlighted MegaMoE kernel is only part of that interval.

| Mean per layer across eight ranks | CANN, regular | DeepGEMM, regular | DeepGEMM, MegaGate |
| --- | ---: | ---: | ---: |
| Decode, 3,200 intervals | 180.75 µs | 139.19 µs | 132.22 µs |
| Prefill, 1,280 intervals | 4,444.92 µs | 4,603.42 µs | 3,528.62 µs |

**Decode · rank 0, step 5, invocation 20.** With the router held fixed, compare the shared FFN operations surrounding MegaMoE in the first two screenshots. With both fusions, each rank issued 800 fewer standalone shared matrix multiplies and 400 fewer output adds over ten decode steps than main.

**CANN with regular routing** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-rank0.zip)

[![CANN with regular routing in decode](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-decode.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-decode.png)

**DeepGEMM with regular routing** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe1-rank0.zip)

[![DeepGEMM with regular routing in decode](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe1-decode.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe1-decode.png)

**DeepGEMM with MegaGate** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/stack2-rank0.zip)

[![DeepGEMM with MegaGate in decode](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/stack2-decode.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/stack2-decode.png)

**Prefill · rank 0, step 2, invocation 20.** With the regular router, the mean interval grew even as the median fell from 4,472.11 to 3,138.09 µs. The two rank 0 traces illustrate execution order. The timing table aggregates all ranks.

**CANN prefill with regular routing** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-rank0.zip)

[![CANN prefill with regular routing in prefill](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-prefill.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/base1-prefill.png)

**DeepGEMM prefill with regular routing** · [Rank 0 trace](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe1-rank0.zip)

[![DeepGEMM prefill with regular routing in prefill](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe1-prefill.png)](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe1-prefill.png)

[Both fusions in prefill](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/stack2-prefill.png) · [Operator counts](https://raw.githubusercontent.com/AkiYangDev/sglang/8d7fffc0b87861ff0bd7cd6b66fcf47fdd67f7cd/moe-operations.csv) · [Reproduction and all-rank data](https://github.com/AkiYangDev/sglang/issues/105)

<details>
<summary>Separate 32-core experiment at 2ac06d25 and its profiles</summary>

**Historical combined measurement.** We compared [community main `2204775c`](https://github.com/sgl-project/sglang/commit/2204775cbaa9e60b37b3967085b54dd9a9ef4901) with the same checkout plus the ten runtime files changed by [`2ac06d25`](https://github.com/sgl-project/sglang/commit/2ac06d25537cf0f13fcaffd24f2ddd283ec25872). Main used the default CANN provider and regular router. The second run selected DeepGEMM for both phases and enabled MegaGate.

| Input / output tokens | Metric | Main | Both enabled | Change | Mean server E2E, main → both (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 / 1 | Input tok/s | 5,393.95 | 5,951.03 | **+10.33%** | 649.57 → 580.18 |
| 2,048 / 1 | Input tok/s | 5,712.49 | 6,462.62 | **+13.13%** | 4,336.93 → 3,868.78 |
| 256 / 128 | Output tok/s | 730.94 | 773.50 | **+5.82%** | 2,794.57 → 2,638.80 |

DeepSeek-V4.1-Flash (1214), eight 32-core NPUs, TP8/EP8/attention DP8, CANN 9.3.0.P250, PyTorch 2.13.0, eager prefill with 1,024-token chunks, full decode graphs. Each row uses 12 timed batches of 16 random prompts generated from matching seeds per revision. All 192 requests per configuration and workload completed with zero cached tokens and zero retractions. Throughput is total tokens divided by the sum of the 12 batch durations, with profiling off.

**Output agreement vs. main.** First-token matches were 167/192, 180/192 and 175/192 in table order. At 256/128, 20/192 complete sequences matched.

[Download the four rank 0 traces and clients](https://raw.githubusercontent.com/AkiYangDev/sglang/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/ascend950-2204775c-2ac06d25.zip) · [Launch and reproduce](https://github.com/AkiYangDev/sglang/blob/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/reproduce.md) · [Batch timings](https://github.com/AkiYangDev/sglang/blob/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/throughput.json) · [All eight ranks](https://github.com/AkiYangDev/sglang/blob/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/a5-ranks.csv) · [Individual layer timings](https://github.com/AkiYangDev/sglang/blob/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/a5-spans.csv)

We profiled a separate batch of 16 requests (256 input, 64 output). Each rank recorded four prefill steps of 128 tokens and ten decode steps at local batch size two. Each step runs 40 MoE layers. For each layer we measured from the **end of RmsNorm to the start of MhcPost** on the same device stream, including gaps. This covers routing and the shared FFN even when they run outside MegaMoE.

| Phase | Intervals | Mean µs, main → both | Median µs, main → both | Tasks per rank |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 1,280 | 3,896.76 → 3,368.63 (−13.55%) | 3,811.17 → 3,198.69 (−16.07%) | 2,084 → 1,124 |
| Decode | 3,200 | 223.09 → 196.41 (−11.96%) | 176.82 → 154.69 (−12.51%) | 5,210 → 2,410 |

Over ten decode steps, each rank replaced 400 router projections and 400 standalone Top-K calls with 400 MegaGate calls. Fusing the shared expert removed 800 separate quantized matmuls, 400 clipped SwiGLU operations and 400 output adds per rank. The fused MegaMoE kernel itself takes on more work. On rank 0 its mean decode time **increased** from 183.07 to 205.83 µs while the surrounding interval **fell** from 234.87 to 222.89 µs.

Median decode intervals fell on all eight ranks. Prefill medians fell on six ranks and rose on ranks 2 and 4. The comparison measures the combined effect of both options.

| Phase | Main | Both enabled |
| --- | --- | --- |
| Prefill | ![Main prefill, rank 0, occurrence 132](https://raw.githubusercontent.com/AkiYangDev/sglang/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/prefill-main93a.png) | ![DeepGEMM prefill, rank 0, occurrence 132](https://raw.githubusercontent.com/AkiYangDev/sglang/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/prefill-fused93a.png) |
| Decode | ![Main decode, rank 0, occurrence 373](https://raw.githubusercontent.com/AkiYangDev/sglang/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/decode-main93a.png) | ![DeepGEMM decode, rank 0, occurrence 373](https://raw.githubusercontent.com/AkiYangDev/sglang/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/decode-fused93a.png) |

</details>
