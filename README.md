# DSpark paged SWA on 8 × H20-3e

Evidence for [sgl-project/sglang#59599](https://github.com/sgl-project/sglang/pull/59599). See the PR for launch and client commands. Run `python verify.py` here with Python 3.9+ to reproduce the counts and arithmetic means. No GPU or external packages are needed.

- **base** ran SGLang at `c7cb00f0f8`. **head** ran the same checkout with the two production changes from `8ee84f56`. Both used DeepSeek-V4.1-Flash-1214, TP8/EP8, static verify, width 6 and temperature 1.
- **warm.jsonl** files contain all 36 measured batches per run in client order after four warmup rounds. **client.log** files preserve the printed result blocks without startup messages or local paths. Full-batch throughput comes from the JSONL. The table rounds decimal means half up.
- **tp0.log** files contain draft storage and all rank-0 decode lines, including warmup. Process IDs were removed. The last server throughput reading corresponds to the client's last generation throughput. The table averages client measurements.
- **capture.txt** and **sampled.txt** list cache directory keys for `_committed_swa_locations.cubin` at server readiness and after sampling. Main started without this kernel. The second run inherited all 32 main entries. Count only new keys in each phase. Each count covers distinct cached binaries across the shared directory, not compilation attempts per GPU.
- **keys.jsonl** records the new keys per run, creation phase and batch size inferred from Triton IR. For a fixed slot bound, divide the bound by 6. A runtime BS argument is labeled `runtime`. The first sampling phase includes warmup. The verifier checks the exported keys against both snapshots.
- **results.png** shows the verifier output. **logs.png** shows saved log excerpts from the last measured batch plus the startup storage lines. Both were rendered after the runs.
