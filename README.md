# Matched HT and LL Decode measurements

Single host, eight 28-core Ascend 950DT NPUs, CANN 9.3.0.P250, PyTorch 2.13. Flash 1214 text generation with TP8, EP8, attention DP8, no speculation and Engram on device. Both graph paths used the same weights, packed experts, KV budget and 8,192-row HT-only Prefill buffer. The separate LL buffer has 16 rows.

## Performance

Run `python3 summary.py` to recompute the paired changes from [pairs.csv](pairs.csv). The client used streaming /generate, greedy fixed-length token-ID requests, no rate limit and zero prefix hits. A wave issues all requests concurrently. Requests are pinned round-robin across DP ranks.

| Case | Input | Output | Requests per wave |
|---|---:|---:|---:|
| tiny | 128 | 32 | 1 |
| decode8 | 256 | 64 | 8 |
| decode128 | 64 | 64 | 128 |

The diagnostic run captured two graphs per bucket in one process group. In [captured policies](dynamic-graphs.txt), 8192 False and 16 True denote the buffer capacity and LL flag. A test harness switched graphs at wave boundaries. Round 0 is warmup. Each of the remaining 12 pairs alternates order, with the same inputs and a cache flush before each wave. All 3,288 measured requests completed at the requested length.

[Paired results](paired.txt) report medians of per-wave client means, output tokens divided by whole-wave duration, and rank 0 graph time per replay. Changes are median ratios within pairs. Intervals resample pairs 5,000 times. At concurrency 128, HT round 1 had 12.62 s mean TTFT and LL round 2 had 1.22 s. Both remain included. Removing both entire pairs leaves the TPOT change at −19.67%. No independent restart or cold-start throughput comparison is implied.

## Output check

The dynamic run produced 12/12, 96/96 and 653/1536 identical full strings. A second diagnostic run fixed admission, order and per-rank membership at every step. At concurrency 8 and 128, three input sets ran through HT, LL, LL, HT with 64 generated tokens. All 816 cross-arm pairs matched including returned token log probabilities. See [fixed comparison](fixed-order.txt) and [graphs](fixed-graphs.txt).

The timing run selected the workspace before borrowing routing slots. The fixed-order run used the final two modified files in `cfbdb716`, which select inside the provider. Both used separate diagnostic instrumentation. These observations do not imply deterministic output under dynamic admission or benchmark accuracy.

Graph statistics exclude seven startup replays preceding the first warmup wave. These used the same label as a later measured wave. Client measurements only include requests within their respective waves.
