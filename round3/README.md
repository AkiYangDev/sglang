# Engram FP8 scale placement on four Ascend 950DT devices

[Patch](offload.patch) against SGLang `c39c230492`. The main-based tests use the existing Engram backend suite and sampled checkpoint rows. The four-card multimodal service runs apply just the three Python production-file changes to SGLang `6266398bd1` with sgl-kernel-npu `fed157c291`. The model is DeepSeek-V4.1-Flash-1214 (FP8). Inference uses TP4, EP4 and attention DP4, CANN 9.3.0.P250 B221 and full decode graphs for batch sizes 1 and 2.

## Inspect the results offline

From this directory, run these commands with Python 3.10 or later. They require only the standard library.

```bash
python3 audit3.py device host
python3 compare.py device host
```

* [Unit test output](micro/packed-3/unittest.log) and [real MTE gather harness](gather_test.py). Each reported gather time is the median across four ranks, two tables and twelve samples, with ten calls and one synchronization at each boundary per sample.
* [Scheduler excerpts and per-request JSONL](gresults/). The 117 functional examples are separate from the 117 timed responses per configuration. TTFT, TPOT and end-to-end latency are in milliseconds. Throughput sums output tokens and divides by summed wall time across three waves. [Terminal capture](scale-runs.png).
* The first attempt at profiling the device-scale service stalled after all timed requests completed. One NPU reported 98,296 of 98,304 MiB in use. I stopped that service and ran a fresh instance with the same settings for tracing. The reproduction script skips the stalled attempt and performs this separate collection directly.
* [Default trace](device.zip) from [retry](gresults/retry.test) and [host-scale trace](host.zip) from [host](gresults/host.test). Each zip contains four Ascend PyTorch databases and four kernel CSVs. Host metadata has been removed. The task, API, compute and string tables were checked against the local originals. Use MindStudio Insight to inspect the same 622-token prompt and four generated tokens. The two captures have different warm-up histories.

### Device scales · 256 bytes per row

![Default MTE gather](retry-gather.png)

### Host scales · 288 bytes per row

![Inline-scale MTE gather](host-gather.png)

## Reproduce the service comparison

Use a clean host with the required devices and adjust paths, CPU sets and NUMA placement. The image, weights and matching CPython 3.12 aarch64 extensions are external prerequisites. Run with Bash. Pin the checkout to the evidence commit linked in the PR if the branch moves. The launcher waits for readiness, runs the tests and prints the tail of the client log. While it runs, inspect `gresults/<tag>.log` and `gresults/<tag>.test` from a second terminal. Keep the raw server log and admin key private.

```bash
set -euo pipefail
export WEIGHTS=/models/DeepSeek-V4.1-Flash-1214
export EXT_DIR=/build/sglang/python/sglang/srt
export IMAGE=lmsysorg/sglang:cann9.3.0.P250-950-20261223
export CPUS=192-383 MEMS=2,3
npu-smi info
npu-smi info -t topo
lscpu -e=CPU,SOCKET,NODE
git clone --single-branch -b evidence/ds1214-four-npu-6266398 https://github.com/AkiYangDev/sglang.git fm4-r3
cd fm4-r3
mkdir -p experiment/gresults
cp *.py *.sh red-*.png yellow-*.png blue-*.png graph-batch.png sg-fia.png experiment/
cp round2/{balanced.py,load.py,run-micro.sh} round3/{*.py,*.sh,offload.patch} experiment/
cp round2/gresults/matrix.jsonl experiment/gresults/
cd experiment
git init -q
bash prepare.sh
git apply --check --include='python/*' offload.patch
git apply --include='python/*' offload.patch
cp graph-serve.sh serve.orig
sed 's/2000 + int(run)/2001/' measure.py >match.py
for tag in host device retry; do
  bash run.sh "$tag"
  test "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' ds1214-fm4)" = "$PWD"
  docker stop -t 32 ds1214-fm4
  docker rm ds1214-fm4
  sleep 3
done
python3 compare.py device host
```

## Reproduce the main-based checks

```bash
# From fm4-r3/experiment, with the same exported variables.
mkdir -p main
git -C stack fetch --depth 1 https://github.com/sgl-project/sglang.git c39c230492361e73a0a77850ba0bbad8907b58dd
git -C stack archive c39c230492361e73a0a77850ba0bbad8907b58dd python/sglang test | tar xf - -C main
cp run-micro.sh micro.sh gather_test.py offload.patch ops.tgz triton20.py main/
cd main
git init -q
git apply --exclude='docs/*' offload.patch
for ext in mem_cache/rust_tree_core/mem_cache rust_extensions/_multimodal; do
  cp "$EXT_DIR/$ext".cpython-312-aarch64-linux-gnu.so "python/sglang/srt/$(dirname "$ext")/"
done
bash run-micro.sh base-3
bash run-micro.sh packed-3
tail -n 4 micro/packed-3/unittest.log
cd ..
ln -s main/micro micro
python3 audit3.py device host
```

## Admission capacity and long outputs

The supplemental run uses the same inline scales with four running slots per rank, 16,384 KV tokens per rank and decode graphs for batches 1 through 4. The client still uses only eight concurrent requests. The expanded configuration changes all three settings together. The two mixed runs have 336 timed requests each, excluding warm-up. The long-output run uses explicit rank hints and 108 timed requests.

```bash
python3 compare.py mixed room-mix
python3 aggregate.py
python3 compare.py ../../round2/gresults/balanced ../../round2/vgresults/balanced balanced
python3 audit3.py device host room
```

[Mixed traffic](pooled.png) · [Queue samples](schedule.png) · [Long outputs](long-runs.png) · [Four-device profile](room.zip)

After the service comparison, from the same experiment directory, run the following before changing to the separate main checkout.

```bash
bash run.sh room
docker exec -w /work ds1214-fm4 bash recheck.sh
test "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' ds1214-fm4)" = "$PWD"
docker stop -t 32 ds1214-fm4
docker rm ds1214-fm4
python3 service_stats.py mixed room-mix balanced
```
