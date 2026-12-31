# SGLang NPU test evidence

These are archived runs for sgl-project/sglang #61681, #63113, #63114, #63242 and #63366. Each PNG here is a Windows console screenshot taken **after** the corresponding test. The console displayed saved files using `type` or selected lines using `findstr`. The screenshots capture the console client area directly. The text and pixels were not redrawn. No model evaluation was repeated for this archive.

## GPQA Diamond

Each row covers one pass over 198 questions on DeepSeek V4.1 Flash-1214, with 128 evaluator threads. The tree identifies the tested `python/sglang` directory. Each timestamp is copied from that run's `metrics.json`. Folder names are local run labels and only have meaning within their tree.

| Tree | Run | Timestamp | Experts | MegaGate | Correct |
| --- | --- | --- | --- | --- | ---: |
| 29d2f97b | [full4](29d2f97b/full4) | 20261230-221817 | DeepGEMM | on | 185/198 |
| 90c5d2d4 | [cann4](90c5d2d4/cann4) | 20261230-172939 | CANN | off | 183/198 |
| 90c5d2d4 | [cann3](90c5d2d4/cann3) | 20261230-164644 | CANN | on | 182/198 |
| 90c5d2d4 | [full5](90c5d2d4/full5) | 20261230-152908 | DeepGEMM | on | 182/198 |
| dadc3af5 | [cann0](dadc3af5/cann0) | 20261230-124520 | CANN | off | 186/198 |
| dadc3af5 | [cann1](dadc3af5/cann1) | 20261230-132119 | CANN | on | 185/198 |
| dadc3af5 | [full4](dadc3af5/full4) | 20261230-122148 | DeepGEMM | on | 182/198 |

| Tree | #61681 | #63242 | #63113 | #63114 |
| --- | --- | --- | --- | --- |
| 29d2f97b | 16ce4008 | 6b1335e6 | 3e229b02 | 57193323 |
| 90c5d2d4 | b1279cbb | e224c206 | c66178a1 | f27fa780 |
| dadc3af5 | 967e2522 | b9d5821e | 80f864dc | eaec1081 |

The `29d2f97b` run used local provider candidates and has no matched CANN baseline. Only compare the CANN rows within a tree to isolate the router setting. Each question was sampled once without a per-request seed.

Each run directory contains the original `eval.log` and `metrics.json`, a contiguous excerpt of the separate run audit (`audit.txt`), and a screenshot of both text outputs (`terminal.png`). The evaluator log retains progress-bar carriage returns. For example, from a Windows command prompt in this directory run

```bat
type 29d2f97b\full4\eval.log
type 29d2f97b\full4\audit.txt
```

The CSV files contain per-item outcomes with prompts, answers and reasoning omitted. They preserve the evaluator's grades, including incorrect grades for unparsed choices. In each `paired.csv`, `off` and `on` refer to MegaGate with CANN experts, and `combined` uses both DeepGEMM paths.

Run `python verify.py` from an unpacked copy of this commit to check [SHA-256 hashes](SHA256SUMS) and compare scores, completion token totals and stop status with the archived metrics. The [script](verify.py) sums the recorded grades. It does not independently grade answers.

## Other device and CPU checks

The [checks](checks) directory contains the files displayed alongside the PRs' individual experiments. These checks cover different revisions and scopes. See each PR for the corresponding setup.

| Screenshot | Saved output |
| --- | --- |
| [Layer 2 probe](checks/probe.png) | [Diagnostic excerpt](checks/probe.txt) |
| [Routing boundary](checks/boundary.png) | [NPU output](checks/device.txt) |
| [Direct scaling](checks/scaling.png) | [NPU](checks/device.txt) and [CPU](checks/cpu.txt) |
| [EP8 and CANN fallback](checks/native.png) | [EP8](checks/ep8.txt) and [default CANN](checks/default-cann.txt) |
| [Second prefill pair](checks/repeat.png) | [Tiled](checks/tiled-repeat.json) and [single launch](checks/single-repeat.json) |
| [CANN routing replay](checks/replay.png) | [Replay](checks/replay.txt) and [NPU](checks/device.txt) |
| [Visual routing](checks/visual.png) | [Standalone NPU log excerpt](checks/nvis.log) |
