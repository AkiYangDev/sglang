# SGLang H20 and HTTP measurements · 2026-12-26

The files in this directory are standalone benchmark artifacts. Each numbered patch contains only the Python runtime changes measured for that PR. The request, detokenization and Engram comparisons each select one change at a time. The SWA comparison runs in separate Python processes.

## Check the saved results

Run `python check_api_run.py` and `python check_gate.py` in this directory. No GPU or model is needed. The first script joins per-request server times in `validate.tsv` to the two client logs and checks lengths, prefix hits and output IDs. It writes `summary.json`. Each array contains the baseline median, patched median, median paired saving, the two P95s (nearest rank) and the number of pairs with lower patched times. Times are in ms. The gate script prints median replay times in microseconds and the relative change for each case.

## Reproduce

These runs used Linux x86-64, Xeon Platinum 8558, Python 3.12, torch 2.15.0+cu132, Triton 3.9.0, transformers 5.19.0, FastAPI 0.168.5, Pydantic 2.14.4, msgspec 0.23.0, requests 2.34.2 and httpx 0.29.0. SGLang warned that its kernel packages target CUDA 13.4. Both arms used the same environment.

Use a fresh directory containing these files and a working SGLang environment for [c7cb00f0f8](https://github.com/sgl-project/sglang/commit/c7cb00f0f8c7ac79bc0455caef803d4bb15dd286). Set `SRC` to a checkout containing that commit. Set `MODEL` to a local [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) checkpoint for the HTTP runs. The setup uses git, tar and patch to create an isolated copy under `run/`. The source checkout stays unchanged.

~~~bash
bash prepare.sh
cd run
export PYTHONPATH="$PWD/python"
~~~

### 53718 · /generate

On one 8× H20-3e host run `bash serve.sh`. The benchmark-only instrumentation selects the validator by header, times the call after JSON parsing and logs both arms identically. Once the server is ready, in a second terminal in the same run directory execute the following.

~~~bash
python client.py a > client.log
python second.py b > second.log
python check_api_run.py
~~~

Each sweep repeats one pre-serialized prompt per length. The second changes the random seed, reverses length order and flips the initial arm. Four warmup pairs per length and sweep precede 24 measured pairs. Orders alternate within each sweep. The client sends one request at a time over loopback, with no rate cap. TTFT runs from starting the HTTP request to receiving the first SSE line carrying a token. The server returns one greedy token, ignoring EOS. All 288 measured requests reused all but 256 input tokens. At 131,072 IDs the paired median TTFT saving was 9.98 ms, with 48/48 pairs faster. At 4,096 IDs the two sweeps had different baseline latencies and the effect was inconclusive. Stop the server before the single-GPU checks.

### 53757 · /v1/detokenize

Run `python detok.py`. This uses the registered FastAPI routes in TestClient, the checkpoint tokenizer.json and a minimal manager. No inference workers or network are involved. See `detok.log` for the per-request times in ms, with three warmup pairs and 16 measured pairs per shape. Both endpoints were checked on eight inputs each. Timed responses were compared byte for byte.

### 53837 · Engram gate

~~~bash
export CUDA_VISIBLE_DEVICES=0
python gate.py > gate.log
python check_gate.py
python compare_text.py > code.log
~~~

The default SGLang Triton cache and readelf are needed for the instruction comparison. Use a fresh cache if previous compilations were reused. The comparison matches the two multisets of 12 ELF kernel text sections. Debug information is excluded. Mode 0 uses no image IDs, mode 1 uses int32 IDs and FP32 weights, mode 2 uses int64 IDs. The other modes use weights matching the activation dtype. The graph records one call. Each timing is a median of 12 alternating blocks of 50 warm replays. The saved log omits machine-local paths.

### 59599 · DSpark SWA

~~~bash
for tree in python swa_python; do
    PYTHONPATH="$PWD/$tree" TRITON_CACHE_DIR="$(mktemp -d)" python swa.py
done
~~~

See `swa.log` for the original timing lines, baseline first. The 29 graph sizes come from the padded speculative schedule with max BS 80. The script supplies synthetic commit lengths and maps to the production static epilogue and lookup. It checks output on each graph replay and measures the synchronous host time for the subsequent eager lookup at actual BS 80 through 64. The first sweep includes compilation. The next two reuse the cache. The [separate model run](https://github.com/AkiYangDev/sglang/tree/ba70bcbc207e5131b0c7df8a2ea38073869244cf) measured serving throughput.
