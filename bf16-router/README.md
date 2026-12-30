# BF16 routing on Ascend 950DT

The comparison uses TP8, EP8 and Attention DP8 on a single 8-card server with 32 AI cores per device. The software stack was CANN 9.3.0.P250, Python 3.12, PyTorch 2.13.0, torch_npu 2.13.0.post1+dev20261216 and sgl-kernel-npu 2026.11.0.post4. Use a configured SGLang environment with matching runtime dependencies. No model weights or private data are included.

The three SGLang revisions and the combined source tree hash are pinned in [prepare.sh](prepare.sh). The BF16 router changes are in [DeepGEMM-Ascend](https://github.com/AkiYangDev/DeepGEMM-Ascend/compare/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3...ecd80ded062721b82b7e84dcf293c8fec3ea798e). Each run starts a new service with the same DeepGEMM expert path. The reference used the first build (6065b82, MegaGate disabled). Both MegaGate runs used the second build (ecd80de). Only the MegaGate partition policy and documentation changed between these builds. Reproduction uses the second build throughout.

| Run | SGLANG_OPT_DEEPGEMM_MEGA_GATE | DG_MEGA_GATE_BF16_ROUTER |
|---|---:|---:|
| native | 0 | 0 |
| fixed | 1 | 1 |
| default | 1 | 0 |

## Reproduce

Run all commands from this directory. Start with a clean directory and check the stored measurements offline.

```bash
sha256sum -c SHA256SUMS
python3 verify.py
bash prepare.sh
```

In terminal one, start the service. Set MODEL_PATH to the local checkpoint directory.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
bash launch.sh native
```

In terminal two, wait for readiness and run the client.

```bash
until curl -fsS http://127.0.0.1:30168/health >/dev/null; do sleep 3; done
mkdir -p results/native
export SGLANG_ADMIN_API_KEY=$(cat .admin-key)
python3 -u live_client.py results/native | tee results/native/client.log
```

Stop the service and repeat with `fixed` and `default`, using separate results directories. For the single-device checks, run the following outside the timed measurement. Repeat with the precision flag set to 0 for the default.

```bash
export PYTHONPATH="$PWD/pkg:$PWD/dg/tests:${PYTHONPATH:-}"
export DG_MEGA_GATE_BF16_ROUTER=1 ASCEND_RT_VISIBLE_DEVICES=0
python3 -c 'from test_mega_gate import test_bf16_router; test_bf16_router()'
python3 boundary17.py results/fixed
python3 check_candidate.py
```

## Reading the results

- The inputs are generated token IDs. Each case has 2 untimed warmup batches and 12 measured batches of 16 prompts. The client checks for zero cached tokens, zero retractions, the requested lengths and normal completion. The longer generation uses greedy sampling with EOS ignored.
- The first two cases report input tokens per second. The 256/128 case reports output tokens per second. Both use all eight cards. E2E is the mean server-reported request latency. The clock for throughput covers each client request from send to completion. There is one launch per configuration.
- `matches.csv` stores per-request hashes, DP ranks and prefix lengths. `verify.py` checks the request pairing and hashes and recomputes throughput using the terminal batch times. No task accuracy is inferred from token agreement.
- Single-operator comparisons ran after the last measured batch with the service idle. The event timings include eager dispatch effects and cannot establish kernel speedups. Only the arithmetic results are used here. The 128-row and 512-row projection schedules are specific to the measured 32-core setup.
- Each `*-jit.log` contains the SHA-256 of each compiled service kernel and excerpts from its generated source. The macro is 0 for the default and 1 for the fixed run. For the 5,120-channel projection the default used 8 partitions of 640 channels. The fixed run used 10 partitions of 512 channels for 128 rows and one full-width partition for the small batches.
- The operator driver printed `test_bf16_router passed` after the function returned. The function returns immediately when the flag is off, so that line represents a skipped check in the default log. The boundary comparisons and random checks ran in both modes. The additional split probe in the logs was diagnostic and is excluded from the counts.
