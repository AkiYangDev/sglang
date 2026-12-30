# AscendOps validation on `90c5d2d4`

Use the [four-PR checkout and dependencies](https://github.com/AkiYangDev/sglang/tree/485b64401526053d46e0fcb7d9f22091407df880). All checks used the same SGLang runtime tree. The EP8 and default-provider runs used a separate eight-NPU node from the GPQA runs.

## Tiled execution

Run [ep8.py](ep8.py) on eight idle arch35 devices with the `e6f54c1` DeepGEMM wheel. This is an operator test with synthetic MXFP4 routed and MXFP8 shared weights. The adapter uses general Combine and a 4,096-row workspace. Each rank checks the exact BF16 output and the local row count in every tile. The first call and two later calls use identical skewed inputs with an empty rank. [Saved output](ep8.txt) extracts rank 0 summaries from interleaved stdout after the host barrier.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
torchrun --standalone --nproc-per-node=8 ep8.py
```

## Default CANN

A fresh container had no `deep_gemm` on its import path. The server used the same TP8, EP8 and attention DP8 topology as the three GPQA runs. We set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=0` and passed `--moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op"}'`. The [log excerpts](default-cann.txt) show provider selection and two nonempty responses from `/v1/completions` with temperature zero and eight generated tokens each.

## GPQA Diamond

[Regular routing with CANN](cann4.txt), [MegaGate with CANN](cann3.txt), [MegaGate with DeepGEMM](full5.txt). Each excerpt reports one run. All three used the same eight NPUs, model, question order, options and sampling settings. The [paired CSV](paired.csv) records correctness, finish reason and generated token count for each of the 198 questions in dataset order. The columns off, on and combined correspond to these three runs. The same_valid_choice field compares only the two CANN runs. No prompts, model responses or reasoning traces are included.
