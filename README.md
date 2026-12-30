# MegaGate routing on Ascend 950DT

Reproduction files for the 32-core follow-up in [AkiYangDev/sglang#105](https://github.com/AkiYangDev/sglang/issues/105). This is an experiment on a private copy of the installed wheel. It leaves the installed package and SGLang checkouts unchanged.

| Run | Projection result consumed by scoring | Router | Experts |
|---|---|---|---|
| native | BF16, upcast to FP32 | SGLang linear + CANN TopK | DeepGEMM MegaMoE |
| fp32 | FP32 | DeepGEMM MegaGate | DeepGEMM MegaMoE |
| bf16 | Rounded to BF16, upcast to FP32 in the vector kernel | DeepGEMM MegaGate | DeepGEMM MegaMoE |

All three use the same three SGLang PRs. `prepare.sh` pins the source trees. The study uses only the resulting `stack` directory. The `bf16` test applies `patch_gate.py` to the JIT header from DeepGEMM-Ascend e6f54c1 before the first import. Each server uses a fresh cache. The same application arguments are used for all three runs, with the router switch as shown above.

## Reproduce

Use Linux ARM64 with 8 Ascend 950DT cards (32 AI cores per card), Python 3.12, CANN 9.3.0.P250, PyTorch 2.13.0, torch_npu 2.13.0.post1, sgl-kernel-npu 2026.11.0.post4 and SGLang runtime dependencies. The scripts use a local copy of the 198-example GPQA Diamond JSONL, which is not distributed here. Keep that data and model weights outside Git.

```bash
set -e
sha256sum -c SHA256SUMS
python3 verify_router.py
bash prepare.sh
wheel=sgl_deepgemm_ascend-0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl
curl -fL "https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79/wheels/$wheel" -o "$wheel"
echo "91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88  $wheel" | sha256sum -c -
python3 -m pip install --no-deps --no-index --target="$PWD/pkg" "$wheel"
umask 077
python3 -c 'import secrets; print(secrets.token_hex(32))' > .admin-key
ln -s /path/to/gpqa_diamond/train.jsonl diamond-private.jsonl
```

In terminal one, set the checkpoint path and start the server. Run the three variants separately, stopping each server before starting the next.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
bash run_router.sh fp32 server
```

In terminal two, use the same directory, model path and run name. Wait for server readiness before sending requests.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
until curl -fsS http://127.0.0.1:30168/health >/dev/null; do sleep 3; done
bash run_router.sh fp32 client
```

Repeat with `bf16` and `native`. Inspect `runs/router-*/client.log` for `DONE` and `MCQ ... 198`. The two fused runs also report `boundary result 0`.

## Reading the data

- `router-layers.csv` compares both routers on the same 128 Prefill activations per layer on rank 0. Each run follows its own hidden-state trajectory. `same` compares sets, `same_order` compares ordered IDs. `native_stable` and `gate_stable` use stable descending order of scores computed from BF16 logits, with smaller indices first at ties. `gate32` uses the FP32 reference. Error columns are the mean and maximum over rows of the largest absolute difference in normalized weights at the returned expert IDs.
- `router-boundaries.csv` covers two token counts, four expert pairs and six controlled score differences. A tie for the last slot can be broken by an FP32 increment too small to survive BF16 rounding.
- `router-batches.csv` and `router-outputs.csv` contain 12 matched batches of 16 requests per shape and variant. The server is warmed twice per shape. The non-streaming client measures whole batches, excluding the one-shot route capture, warmups, choice tests and synthetic tests. The logs include warmup lines. Decode uses full NPU graphs. Prefill runs in eager mode.
- `router-choice-summary.csv` reports one-token forced-choice scoring. The client normalizes the four candidate log probabilities and compares their argmax. It uses the same shuffled order (seed 42) for all runs. Total variation is half the sum of absolute differences between corresponding probabilities, averaged over questions. This probe has no reasoning trace. It is not comparable to long-form GPQA evaluation. Only aggregates are published.
- `verify_router.py` checks the paired fingerprints and recomputes output matches, throughput and E2E without a device. It prints the recorded choice aggregates. Individual benchmark questions and model responses are excluded.

## Same-service controls

Repeat the two terminal commands with `mix` as the run name. This is an eager Prefill diagnostic on a fresh copy of the experimental kernel. Do not include this run in performance measurements. The driver clears the cache between modes. It reads the selected mode from a file shared by all ranks and runs the same 192 prompts in each mode.

| Mode | Source of rows sent to the experts |
|---|---|
| native | Ordinary routing, using the ordinary output buffers |
| copy | Ordinary IDs and weights copied into the fused slots |
| fused, again | Experimental MegaGate, repeated before and after the controls |
| w | Fused weights only on rows where IDs match in order, ordinary routing elsewhere |
| ids | Entire fused rows only where IDs differ in content or order, ordinary routing elsewhere |
| tiny, large | Fused weights on matched rows with maximum absolute weight difference at most 1e-6 or above 1e-6, respectively. All remaining rows use ordinary routing. |

The threshold is a diagnostic partition. It does not define accuracy requirements. Changing the output of one layer changes the inputs to later layers. Effects from different interventions cannot be added. The final audit records all eight ranks for the first batch only.

## Split-K probe

After stopping the services, run this separately on one idle device using the experimental package prepared in the bf16 run.

```bash
export PYTHONPATH="$PWD/runs/router-bf16/pkg:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0 TORCH_USE_RTLD_GLOBAL=1 OMP_NUM_THREADS=2
mkdir split-output
python3 synth_split.py split-output
```

The test generates 256 synthetic batches of 128 rows and 384 experts. Each FP32 projection is rounded to BF16 after accumulating either the full width or eight consecutive 640-channel products. The first 128 batches sample a bias with standard deviation 0.01 and the remaining 128 use 2.0. Both comparisons use the actual IDs returned by the experimental kernel. `router-split.csv` records the counts and maximum absolute weight error for each seed.
