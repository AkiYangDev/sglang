# DS1214 on Ascend 910C — four SGLang PRs

[Analysis, results and limitations](https://github.com/AkiYangDev/sglang/issues/49)

Extract Measurements.zip and MindStudio-910C.zip in the same directory. Run `python verify.py` with Python 3.10 or newer. Open each *_ascend_pt folder in MindStudio Insight and search for a marker in screenshots.csv. Trace-JSON.zip is optional. All duration columns ending in _ms use milliseconds. Absolute timestamps in windows.csv use nanoseconds.

## Revisions

- SGLang direct vision baseline main53 — a5a5e3a71d9805be8b2037fcaf12f564832e3487
- SGLang base for all new tests — c7cb00f0f8c7ac79bc0455caef803d4bb15dd286. The only delta is a Kimi parser and its test.
- vLLM Ascend vl53 — d07c071d2fecd04d62667bf78008c6331f3a1dbf with vLLM 9d49a78b231fb8d2a278f59806f1d506927d3a46. Selected sources on the installed 0.34 runtime. [Source manifest](https://github.com/AkiYangDev/sglang/blob/8d2d3e0f096eae36c8fb7781e94b3921ba581bbd/main-vision/vision-sources.csv).
- SGLang #59860 — 3a44ee37d7e3646458780af1dc88d82f370a2c79
- SGLang #60711 — 111ea84f1f8ff77f30af4228f26e327925f6b970
- SGLang #61358 — a6faf95018b633365b3d7d3091bb44150a1a353a
- SGLang #61359 — d383880b6798eb2563c93c2ce3f42ed25ef2f06f

The base build has no PRs. The shared build adds #60711, #61358 and #61359. The solo build adds #59860 alone to base. The stack includes all four. Both builds with #59860 use the same optional [vision operators](https://github.com/sgl-project/sgl-kernel-npu/pull/1291).

In a fresh full clone, check out the base commit and merge the four pinned commits with git merge --no-ff. Verify that git rev-parse 'HEAD^{tree}' prints f53a8677ed322658504607748a4018dcf3d75a78. To reconnect the local shallow boundary, we used the exact base tree and recorded parent. All 24 orders in merge-orders.csv were tested with git merge-tree and required no manual edits.

## Measurement harness

Use CANN 9.3.0.P253 B200, TP1, one logical device, CPU affinity 0–79, OMP_NUM_THREADS=2, TASK_QUEUE_ENABLE=1, SGLANG_NPU_VIT_FUSION=1 and SGLANG_NPU_VIT_GRAPH_CAPACITY=0. Set WEIGHTS, IMAGES and RESULTS to the checkpoint, fixture and writable output directories. The scripts require the selected builds and extensions on the Python path. Model weights, tokenizer, image files and built dependencies are not distributed. Input hashes are in outputs.csv. The published scripts parameterize paths, remove unused imports and apply formatting.

1. Use `MODE=base TAG=main53 python vision53.py` to save the reference outputs. Use MODE=vl for vl53 and MODE=pr for solo55 and stack55. Repeat each trial with a rep suffix, e.g. stack55rep. Each trial runs in a separate process. The first trial has a separate profiling pass. The new builds ran in stack, solo, solo, stack order. Baselines used the same script and device.
2. Run cache55.py with MODE=base and TAG=baseca55 or sharedca55. Use MODE=pr for soloca55 and stackca55. Scheduler cases start from prepared items. Prompt cases time the processor. PIL cases select the retained artifact branch on predecoded RGB images.
3. Run join55.py with MODE=pr and TAG=solojoin55 or stackjoin55. Concurrent processor calls feed one TP1 fixed-span batch. Prompt IDs are synthetic. The repeated three-image input is cat, dog, cat. No HTTP, text embedding write or language model forward is timed. Stage comparisons use one run per build and do not cover every subset. Small differences may reflect noise.

## CPU regression tests

The processor, scheduler and context-parallel tests ran on all builds. Builds with #59860 included the three Ascend vision, input and graph suites. Tests used a local tokenizer and disabled accelerator autodetection.

| Build | Tests passed | Subtests passed |
| --- | ---: | ---: |
| #60711 | 25 | 25 |
| #61358 | 25 | 20 |
| #61359 | 25 | 23 |
| Three generic PRs | 29 | 28 |
| #59860 | 209 | 50 |
| All four | 215 | 58 |
