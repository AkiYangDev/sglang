# Reproducing Ascend/sglang #1577 on Ascend 910C

This directory contains the runs for [8b770f9f](https://github.com/AkiYangDev/sglang/commit/8b770f9f722d0d7ab283638e700e498389de728a). Use the files in this directory for this revision. The parent directory contains measurements for earlier code.

The server uses eight physical cards exposed as 16 logical devices, CANN 9.2.0 B064, torch and torch-npu 2.13.0, sgl-kernel-npu 2026.11.0.post4 and DeepSeek V4.1 Flash 1017 W4A8. Use Python 3.12 and AISBench 3.1.0 on the client. Prepare the SGLang and Ascend dependencies in advance. The server and client share the same network namespace and working directory. Mount the model at `/weights` and copy the contents of this directory to a fresh `/a3` on both sides.

## Start the server

```bash
cd /a3
bash setup-source.sh
bash start.sh
```

The setup script verifies the artifact checksums, fetches one commit from the PR author's fork and checks each file changed by the PR. The launch script sets `SGLANG_NPU_DSV41_PAGED_INDEXER=1` and binds to localhost. It uses the default expert placement, with no redundant experts or EPLB.

## Run the client

Run these commands in order in the client environment once the server is ready. Leave the same server running between measurements. Use a fresh output directory for each run.

```bash
cd /a3
python3 prepare.py
python3 warm.py
python3 check_output.py
ais_bench z512.py --mode perf --num-warmups 0 --work-dir pagecheck512
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir pagefirst1024
python3 check_output.py
ais_bench z1024.py --mode perf --num-warmups 0 --work-dir pagesecond1024
```

Each pass sends 1,024 requests at an uncapped arrival rate. All requests share a synthetic 131,072-token prompt generated with seed 42. The client sends token IDs through the built-in VLLMCustomAPI. Each request generates 1,024 tokens with temperature zero and EOS ignored. Warmup sends two rounds to every DP rank. Each measured request hits the shared prefix and recomputes the last 128 tokens. The independent greedy check compares a single response against a reference digest. This prompt gives highly repetitive output and favors speculative decoding.

## Check the recorded results

Run `python3 verify-results.py` in this directory to recompute the submitted measurements from the exported client rows and server counters. Each row in `results.csv` covers the first request start through the last completion. The per-card rate is output tokens per second divided by eight. The `.png` files are live terminal captures. The `.tty` and `.log` files preserve the original output. The `*-prefill.csv` files contain batch-level cache counts. The `*.prom` files contain only the counters needed for these checks.

`device37.txt` and `graph37.txt` contain the numeric lines from separate operator tests. Each timing pair lists the earlier PR revision (2aa6d7c8) first, then 8b770f9f. The two dimensions are requests and query rows per request. See [#1577](https://github.com/Ascend/sglang/pull/1577) for the comparison protocol and limits.

## Optional operator comparison

Run these separately on an idle device after setup, with the same kernel package and environment as the server. The original tests used logical device 9. Substitute an available device if needed. The scripts compare the two page implementations in one process and also invoke the native sparse operator.

```bash
cd /a3
source env.sh
curl -fLsS https://raw.githubusercontent.com/AkiYangDev/sglang/2aa6d7c89090a47bc42f7a4ca7be106fa637d103/python/sglang/srt/hardware_backend/npu/attention/dsv41_a3_paged_indexer.py -o previous_indexer.py
echo '4b6127a3b62f3b657f123c44928a64b829e7213d61c92bbd6e4e968a4415904d  previous_indexer.py' | sha256sum -c -
python3 device37.py npu:9
python3 graph37.py npu:9
```
