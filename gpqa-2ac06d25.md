# SGLang #61681 · GPQA Diamond on Ascend 950

This is one pass over all 198 GPQA Diamond questions with both MegaGate and shared-expert MegaMoE enabled. It tests the combined path. It has no paired main score.

## Server

Use the [runtime checkout instructions](https://github.com/AkiYangDev/sglang/blob/e22ca03865ebeba5652cd1701a6f30febe1ecc7f/reproduce.md#compare-these-two-revisions) for `fused93a`. The runtime is [community main at 2204775c](https://github.com/sgl-project/sglang/commit/2204775cbaa9e60b37b3967085b54dd9a9ef4901) plus the ten SGLang runtime files changed by [#61681 at 2ac06d25](https://github.com/sgl-project/sglang/commit/2ac06d25537cf0f13fcaffd24f2ddd283ec25872). The verified Python tree contained 8,356 files.

Use eight 32-core Ascend 950 devices with CANN 9.3.0.P250, torch 2.13.0, torch-npu 2.13.0.post1 and the [DeepGEMM-Ascend e6f54c1 ARM64 wheel](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/1224/wheels/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl) with SHA-256 `91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88`. Set `TREE` to the patched checkout and `MODEL_PATH` to the official FP4 DeepSeek-V4.1-Flash-1214 weights. In an initialized CANN environment with the wheel installed, launch the following server.

```bash
export PYTHONPATH="$TREE/python:${PYTHONPATH:-}"
export TORCH_USE_RTLD_GLOBAL=1 HF_HUB_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export SGLANG_NPU_ENGRAM_PREFILL_REDUCE_ROWS=512 SGLANG_WARMUP_TIMEOUT=1500
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
cfg='{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only --reasoning-parser deepseek-v4 \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$cfg" \
  --disable-shared-experts-fusion --context-length 131072 \
  --chunked-prefill-size 8192 --max-running-requests 128 \
  --mem-fraction-static 0.875 --max-total-tokens 2228224 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 16 --cuda-graph-bs-decode 1 2 4 8 12 16 \
  --host 127.0.0.1 --port 30178 --dist-init-addr 127.0.0.1:55781
```

Compared with the short throughput workload, this evaluation uses a 131,072 token context, 128 concurrent requests, 8,192 token prefill chunks, larger KV capacity and decode graphs up to 16 local rows. The DeepSeek reasoning parser separates the answer from reasoning. No profiling was active.

## Evaluation

Use the SGLang-pinned `sgl-eval==0.1.3` in a separate client environment. The client used a local copy of the original [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) Diamond split. If the split is already accessible through your dataset cache, omit `--from-dataset diamond.jsonl` to let sgl-eval load it directly.

To use a local copy as in this run, place the authorized 198-row Diamond split in `train.jsonl`. Format the questions with the same sgl-eval function and choice seed as its built-in GPQA loader.

```bash
python -m pip install sgl-eval==0.1.3
python - <<'PY'
import json
import random
from pathlib import Path
from sgl_eval._vendored.nemo_skills.dataset.gpqa.prepare import write_data_to_file

rows = [json.loads(line) for line in Path("train.jsonl").read_text().splitlines()]
assert len(rows) == len({r["Question"] for r in rows}) == 198
random.seed(42)
write_data_to_file(Path("diamond.jsonl"), rows)
PY

sgl-eval run gpqa --base-url http://127.0.0.1:30178/v1 --model dsv41 \
  --num-examples 198 --n-repeats 1 --num-threads 128 \
  --temperature 1 --top-p 1 --thinking --reasoning-effort max --max-tokens 125000 \
  --from-dataset diamond.jsonl --out-dir results
```

The prepared input SHA-256 was `b0f7cc83215b28f9070723824ca25da4f96ec2dee43fdfa30c380b06b4343d19`. Choice order uses seed 42. Model sampling uses temperature 1, top-p 1 and no fixed generation seed. Individual runs can vary. The model sees only the benchmark prompt with the question and four choices. One sample per question measures pass@1. No retries for incorrect answers and no manual answer extraction were used.

Run `python audit.py results/sgl_eval_gpqa_*` in a clean run directory to check coverage and count the grader's existing `symbolic_correct` values. The evidence excludes questions, answers, predictions and model reasoning.

