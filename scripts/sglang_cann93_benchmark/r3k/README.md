# DeepSeek V4.1 Flash on Ascend 950DT, R3-K 4K prefill

This branch restores the SGLang and benchmark source used for the R3-K run. The snapshot was compared with the full source tree in the archived rerun. The 11 content changes are based on `256899a53cf7543efe79d9ea9e700f4f663289a4`, with text line endings normalized for Git.

| Run | New tokens/s/NPU | Mean step time |
| --- | ---: | ---: |
| Original | 24,501.90 | 167.171 ms |
| Rerun | 24,454.50 | 167.495 ms |

Both used eight Ascend 950DT devices, DP8/EP8/CP1, 384 routed and 32 redundant experts, forced round-robin routing, and ZOS. Each request had 131,072 input tokens, with 126,976 cached and 4,096 processed during prefill. The offline scheduler emitted one output token per request. The benchmark measures 10 steady-state steps on rank 0, then captures two CPU/NPU Level 1 profiler steps separately.

## Run inside the CANN environment

Use the matching CANN 9.3.0-beta.1 runtime, `torch_npu`, `sgl-kernel-npu`, DeepGEMM-Ascend and CANN SHMEM packages, and the V4.1 Flash 1017 model checkpoint. The benchmark imports those installed dependencies at runtime. `R3K_DEPS_DIR` can point to them if they were installed in a separate directory. When using the original compiler shim, point `R3K_CANN_HOME` at that toolkit directory after sourcing the actual toolkit environment. Existing CANN and JIT cache environment variables can be set by the caller.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
export R3K_CANN_ENV_SCRIPT=/path/to/cann/set_env.sh

bash scripts/sglang_cann93_benchmark/r3k/run.sh --check
bash scripts/sglang_cann93_benchmark/r3k/run.sh /tmp/r3k-prefill-4k
```

Use an idle eight-card host. The launcher takes its CPU affinity from the benchmark's `local12` preset. On another host, review that preset against `npu-smi info -t topo` before applying it. The launcher writes `metrics.jsonl` and `traces/` to the supplied path. In this snapshot, `--yoco_clip 140` enables bounded replay through a boolean flag.

The original NPU results were measured before this launcher was packaged. The launcher forwards the recorded arguments and performance knobs. Model weights, CANN and vendor packages are runtime dependencies.
