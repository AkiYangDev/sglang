# W4A4 operator audit on an eight-device Ascend 950 appliance

The [original environment](../README.md) and the DeepGEMM-Ascend wheel are unchanged. Use a clean directory with the scripts in this folder. No SGLang server or model checkpoint is required. Multiple scripts append observations, so keep one directory per run.

## Inspect the recorded data

Download [the profiler archive](w4a4-ep8-profiles.zip) and the files in this folder. Extract the zip into this directory. The SHA-256 of the archive is `8bcc41b7f27d5a8ad8d0de3b1f9ac989827386b8f64b50deaa502f20bf8786d3`.

```bash
python3 -m zipfile -e w4a4-ep8-profiles.zip .
python3 analysis.py
```

Compare with [audit.txt](audit.txt). Each of the three shapes has a PyTorch profiler database and kernel CSV per rank. Open rank 0's `trace_view.json` in MindStudio Insight for the device slices. The two host screenshots use the rank 0 database. The capture JSON files record the exact slice names, timestamps and streams. For each shape the first two hardware screenshots select the fifth MegaMoE call of the first W4A8 and W4A4 groups. The host scopes contain ten calls each. Device and host clocks are compared by raw timestamp within one rank.

## Reproduce on device

The appliance uses UBMEM layer 0. Set the first variable only on that topology. Run from a writable directory. The profiler output root is /work inside the original container. To use a different location, replace /work/ in tprof.py with the desired absolute directory before launch.

```bash
export DG_EP8_NETWORK_LAYER_INDEX=0
export OMP_NUM_THREADS=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_USE_RTLD_GLOBAL=1
for test in tprof num reference ablate
do
  TAG="$test" torchrun --standalone --nproc-per-node=8 "$test.py" || exit 1
done
python3 analysis.py
```

Each test prints DONE. The profiler may warn about stopping in RECORD. The analysis checks all 24 databases for complete groups, including the last one. Level 0 gives durations without hardware counters. No service throughput, TTFT or benchmark accuracy is measured.

* `tprof.py` records ten calls per scope on every rank in A8, A4, A4, A8 order after warmup. The stage variant starts with BF16 and excludes MegaMHC. Profiling changes launch overhead. Use this run to locate tasks, and use unprofiled measurements for speed.
* `num.py` compares two full FP4/FP8 expert paths and repeats with zero route weights and equal decoded inputs. Use the double-precision statistics in the JSONL files. The inherited float32 cosine diagnostic can exceed one even for identical tensors. It is excluded from the comparison.
* `reference.py` uses six unique local routes but only the first contributes. The shared weights are zero. A separate CPU calculation unpacks E2M1 weights, applies their fixed 2^-7 scale, performs FP32 matrix multiplies with BF16 output rounding, and switches MX precision independently at the two inputs. ref0/ref1 compare device output with the matching formula. cross0/cross1 change the intermediate precision. vs_bf16 uses the original BF16 input and leaves the SwiGLU output unquantized, with the same weight values.
* `ablate.py` compares direct A8, direct A4, staged A8 and staged A4 in captured graphs using the same MegaMHC input. It checks each direct/staged output pair for exact equality. The four columns of each timing row are in this order regardless of launch order. Take the maximum rank time per trial, then the median of 12 trials. The last column in audit.txt calculates the median of per-trial savings separately to reveal sensitivity to run order.
