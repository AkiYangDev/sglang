# DeepSeek V4.1 Flash MoE comparison

[Measurements, scope and commands](https://github.com/AkiYangDev/sglang/issues/105)

The five run names are `base1` (upstream CANN), `gate1` (CANN with MegaGate), `moe1` (DeepGEMM with the original router), `stack1` (three PRs) and `ref1` (1202 MoE code ported onto the same host). The comparison uses eight cards and excludes profiler runs from throughput.

- `prepare.sh` pins SGLang revisions and checks the source trees. `make_ref.py` shows the full port for the 1202 comparison.
- `launch.sh` starts one service. Run `client.py` once per service in a fresh output directory. Run `profile_decode.py` afterwards in that directory to collect both stages.
- `*-client.log` contains the complete client output including warmups. `*-profile.log` records the separate profile request.
- `batches.csv` lists all measured batches and deterministic input fingerprints. `requests.csv` reports aggregate rates. The non-streaming client does not measure arrival time of the first token.
- `*-rank0.zip` contains the original rank 0 files. Extract the archive and open each stage's `ASCEND_PROFILER_OUTPUT/trace_view.json` in MindStudio Insight. Each PNG shows one selected call on device 0.
- `*-all-ranks.zip` contains all eight ranks' step markers, operation counts, sequences, event indices, durations and source hashes. `intervals.csv` reports each MoE interval. `operators.csv` summarizes the intervals. `hbm-samples.csv` records board memory samples during measured batches.
- `collect.py` runs in the output directory for each service. `report.py` and `evidence.py` read local run directories containing the original responses, logs and collected results. The package omits private server logs and raw model text. The CSVs and compressed profiling data allow independent recomputation of throughput and device timing.
- `repeat.py` checks repeatability after clearing the cache. `probe.py` tests workspace sizes and tile boundaries on EP8 using synthetic weights. Neither result enters the model throughput calculation.

Run `sha256sum -c SHA256SUMS` in this directory to verify downloaded files.
