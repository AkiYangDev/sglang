# #61681 on Ascend 950 · 26 December 2026

Both runs used the same eight 32-core devices, DeepSeek-V4.1-Flash (1214), CANN 9.3.0.P250, Python 3.12, PyTorch 2.13.0, torch-npu 2.13.0.post1 and [this ARM64 wheel](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/1224/wheels/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl). The wheel SHA-256 is `91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88`.

## Compare these two revisions

| Label | SGLang Python tree | AscendOps |
| --- | --- | --- |
| main93a | Community main [2204775c](https://github.com/sgl-project/sglang/commit/2204775cbaa9e60b37b3967085b54dd9a9ef4901) | CANN, regular router |
| fused93a | The same main plus the Python changes from [#61681 at 2ac06d25](https://github.com/sgl-project/sglang/pull/61681) | DeepGEMM shared-expert MegaMoE and MegaGate for both phases |

These commands recreate the two runtime trees in fresh directories from a clone of sgl-project/sglang with the revisions available. The measurements used SHA-checked Python files. The new base did not overlap with the PR's ten production files.

```bash
git fetch origin main refs/pull/61681/head
main=2204775cbaa9e60b37b3967085b54dd9a9ef4901
pr=2ac06d25537cf0f13fcaffd24f2ddd283ec25872
base=db735a34e7cb337d2feddf2d69ef8944f633cd26
git worktree add --detach ../main93a "$main"
git worktree add --detach ../fused93a "$main"
git diff --binary "$base" "$pr" -- python/sglang | git -C ../fused93a apply -
```

## Run one server at a time

In the same initialized CANN environment, install the wheel and use the same local weights. Set `TREE` to the absolute worktree path and `MODEL_PATH` to the model directory. Set `SGLANG_ADMIN_API_KEY` to a private value shared with the client. Use `K=main93a` first, then repeat with `K=fused93a` and its matching worktree. Wait for the first server to exit before starting the second.

```bash
export PYTHONPATH="$TREE/python:${PYTHONPATH:-}"
export TORCH_USE_RTLD_GLOBAL=1 HF_HUB_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export SGLANG_NPU_ENGRAM_PREFILL_REDUCE_ROWS=512 SGLANG_WARMUP_TIMEOUT=1500
case "$K" in
  main93a)
    export SGLANG_OPT_DEEPGEMM_MEGA_GATE=0
    cfg='{"prefill":"fused_op","decode":"fused_op"}'
    ;;
  fused93a)
    export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
    cfg='{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
    ;;
  *) exit 2 ;;
esac
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name dsv41 --device npu \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 --language-model-only \
  --attention-backend dsv4 --page-size 128 \
  --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$cfg" \
  --disable-shared-experts-fusion --context-length 8192 \
  --chunked-prefill-size 1024 --max-running-requests 16 \
  --mem-fraction-static 0.875 --max-total-tokens 24576 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 2 --cuda-graph-bs-decode 1 2 \
  --host 127.0.0.1 --port 30168 --dist-init-addr 127.0.0.1:55681
```

From a second terminal in the same environment and filesystem, run these commands from the extracted archive. Set `K` to the label of the running server. The client sends non-streaming requests to localhost.

```bash
python3 bench.py "$K"
python3 profile_with_p.py "$K" profile
```

## Read the results

- Each setting has 12 timed batches of 16 greedy requests. The two runs use identical random input token IDs for each batch. The first script times 256 input and 128 output tokens after three warm-ups. The second times 256 and 2,048 input tokens with one output token after two warm-ups per length. Profiling starts only after these measurements.
- In `throughput.json`, `mixed` reports output tokens/s. The 256 and 2048 keys report input tokens/s. Median batch throughput uses the median of the 12 durations. Aggregate throughput divides all counted tokens by the sum of those durations. Mean server E2E comes from the 192 response metadata records. It includes scheduling. One-token E2E is a proxy for first-token latency. No streaming TTFT was measured.
- The separate trace uses 16 requests with 256 input and 64 output tokens, seed 912. Open one extracted `*_ascend_pt` directory at a time in MindStudio Insight. Both phases include the rank 0 trace, operator statistics, kernel details and profiler metadata. `a5-ranks.csv` and `a5-spans.csv` cover all eight ranks.
- In each device stream, locate MegaMoE and measure from the end of the preceding RmsNorm to the start of the next MhcPost. Both boundary tasks are excluded. This includes routing, shared FFN, dispatch, combine and any gaps on that stream. The two MegaMoE kernels alone cover different work. The displayed pair uses the same occurrence number and time scale. Its summed absolute distance from the two respective median spans is minimal.
- Each prefill step has 128 tokens per rank at chunk size 1,024 across eight ranks. The 2,048-token test repeats scheduler chunks. These runs do not measure the larger internal 4,096-row workspace tiling path. They compare the combined configuration, with no attempt to assign a separate speedup to MegaGate.

- The step markers identify the host phase. Device work is asynchronous and can outlive a host marker. We count all device occurrences in the separate phase exports, match each to its trace timestamp and name, and compare equal ordinals. The two screenshots per phase are unmodified Timeline views. The selected slice shows only the kernel, while the CSV measures the surrounding region.
