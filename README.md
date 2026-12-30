# DeepGEMM-Ascend MegaMoE W4A8 / W4A4

Run on one otherwise idle eight-device Ascend 950 node with 28 AI cores per device, Python 3.12, torch 2.13.0, torch_npu 2.13.0.post1, CANN 9.3.0.P250 and the ARM64 DeepGEMM-Ascend build from AkiYangDev/DeepGEMM-Ascend at e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3.

The wheel SHA-256 is 91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88.
Use a new working directory for each run. The scripts append per-rank observations. On the tested appliance only, select the HCCL network layer with UBMEM before running.

```bash
export DG_EP8_NETWORK_LAYER_INDEX=0
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=68
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=2
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_USE_RTLD_GLOBAL=1
TAG=local torchrun --standalone --nproc-per-node=8 pair.py
TAG=local_graph torchrun --standalone --nproc-per-node=8 fused.py
python3 summarize.py local local_graph
```

To reduce the saved measurements, run the following command without an NPU.

```bash
python3 summarize.py appliance appliance_graph server server_graph
```

The first column of each raw timing pair is W4A8. The second is W4A4. Each value is microseconds per call. Timings from the slowest rank are aggregated independently for each arm in each trial before taking the median. The .txt files contain selected rank-zero terminal lines. Use the JSONL files for the eight-rank results.

Both modes apply the same route weights before requantization. Low-latency Combine is disabled. The synthetic weights and chosen routes are identical across each pair. The direct graph adds the MegaMHC producer with synthetic inputs and uses its normalized activations. Compare the two arms within each measurement only. This does not measure model accuracy or serving throughput.
