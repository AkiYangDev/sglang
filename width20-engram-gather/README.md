# Gathering Engram hash IDs for short prefill batches on Ascend 910C

These measurements combine [#1577](https://github.com/Ascend/sglang/pull/1577) at 8b770f9f with the cache lookup from [#1580](https://github.com/Ascend/sglang/pull/1580) at 5966d77e. The NPU routing code in `topk.py` matches the implementation evaluated in [#1581](https://github.com/Ascend/sglang/pull/1581). When dynamic dispatch has a single copy of each logical expert and an active count buffer, it maps routes and counts valid tokens together. The placement can still change during graph replay. The setup script checks the source version and the original files before installing the changes. The first pass followed prefix warmup. Two repeats used the same live server. All three runs are included. Online EPLB remains active throughout all passes, including timed generation.

The server uses eight physical cards exposed as 16 logical devices, CANN 9.2.0 B064, torch and torch-npu 2.13.0, sgl-kernel-npu 2026.11.0.post4 and DeepSeek V4.1 Flash 1017 W4A8. Use Python 3.12 and AISBench 3.1.0 on the client. Prepare the SGLang and Ascend dependencies in advance. The server and client share the same network namespace and working directory. Mount the model at `/weights` and copy the contents of this directory to a fresh `/a3` on both sides.

This experiment keeps the launch settings and code from `width20-attention-overlap` and changes only `engram.py`. When a small batch admits new requests, each attention DP rank supplies hash IDs for its own rows. On Ascend 910C the experiment gathers these integer IDs in equal-sized blocks and removes any padding before lookup. All ranks, including idle ranks, use the same global counts. The original path still handles larger batches, context parallelism, and fixed-size verification graphs. Embedding values are looked up and reduced in the same order as before.

During graph capture on Ascend 910C, the target verification path can schedule the compression and index selection work for ratio 1 and 2 on an auxiliary stream. The query projection and sliding-window KV work stay on the original stream. The two streams join before attention. Use a clean shell with `SGLANG_NPU_USE_MULTI_STREAM=1` set by the launch script and `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP` left at its default.

## Start the server

```bash
cd /a3
bash setup-source.sh
bash start-ids20.sh
```

The setup script verifies the artifact checksums, fetches one commit from the PR author's fork and checks each file changed by the PR. The launch script sets `SGLANG_NPU_DSV41_PAGED_INDEXER=1` and binds to localhost. The server starts from the default placement with zero redundant experts. Online EPLB uses dynamic dispatch, samples the most recent 64 passes and checks the placement every 256 iterations. Updates run in chunks of four layers. The server never loads an offline placement file. The *-eplb.csv files contain start and end notifications from each DP rank. The elapsed interval includes model work between updates, so it is not a measure of pure transfer cost.

## Run the client

Run these commands in order in the client environment once the server is ready. Leave the same server running between measurements. Use a fresh output directory for each run.

```bash
cd /a3
python3 prepare.py
python3 warm.py
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir ids20
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir hotids20
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir checkids20
```

Each pass sends 1,024 requests at an uncapped arrival rate. All requests share a synthetic 131,072-token prompt generated with seed 42. The client sends token IDs through the built-in VLLMCustomAPI. Each request generates 1,024 tokens with temperature zero and EOS ignored. Warmup sends two rounds to every DP rank. Batch totals and server counters show each measured request hits the shared prefix and recomputes the last 128 tokens. The independent greedy check compares a single response against a reference digest. This prompt gives highly repetitive output and favors speculative decoding.

## Check the recorded results

Run `python3 verify-results.py` in this directory to recompute the submitted measurements from the exported client rows and server counters. Each row in `results.csv` covers the first request start through the last completion. The per-card rate is output tokens per second divided by eight. The `.png` files are live terminal captures. The `.tty` and `.log` files preserve the original output. The `*-prefill.csv` files contain batch-level cache counts. The `*.prom` files contain only the counters needed for these checks.

AL counts generated tokens per verification, including bonus tokens. The native client did not record accepted and proposed draft counts. The strict acceptance rate is unavailable.
