# EP8 prefill boundaries and small decode batches

[Standalone SGLang #63114](https://github.com/sgl-project/sglang/pull/63114) at `84d96591` with [sgl-kernel-npu #1404](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) at `8d622a2a` and DeepGEMM-Ascend `e6f54c1`. Eight 32-core 950DT NPUs, CANN 9.3.0.P250, PyTorch 2.13.0. Each run started a new process group with an empty JIT cache. All 8,552 SGLang Python package files matched the Git tree before the run.

Each rank used one 8,192-row workspace (1,620 MiB) throughout each run. Both runs forced general Combine through the workspace capacity, with no hash layers. The probe checks that a peer reporting 8,193 rows is rejected before launch. It counts calls to the MegaMoE operator and verifies every output against a BF16 reference with zero tolerance.

![Terminal reading both original EP8 logs](boundary.png)

| Run | Input sequence | Result per rank |
| --- | --- | --- |
| [4,097 rows on the first call](r2.log) · [probe](r2-edge.py) | Ten layouts, including uniform 4,096, 4,097 and 8,192 rows. Each layout uses both route copies and writes to borrowed slots, then one-row and uneven decode inputs. | 20 prefill and 20 decode calls passed |
| [Historical row order](r3.log) · [probe](edge.py) | 257 rows per rank, then rank 0 takes 4,096 → 4,097 → 8,192 while its peers keep the same inputs. The fifth layout moves the largest batch to rank 3. Two decode calls follow. Repeat on the same workspace. | 12 cold-pass and 12 warm-pass calls passed |

Both runs use real NPU operations and HCCL with synthetic weights and injected scheduler and parallel metadata. The probe stages activations from BF16. Direct writes here refer to **route indices and weights only**. No MegaGate or MegaMHC kernel is required. The host timings in the logs include setup, JIT or readback and are diagnostic only.

The earlier timeout occurred with a 4,096-row tiled implementation. This run checks the current single-call implementation with those row counts. We could not verify the identity of the historical machine. These results do not establish the cause of that timeout.

## Reproduction

Use a fresh single-host environment for each command with eight idle NPUs, SGLang checked out at `84d96591` in `/tmp/suite` and the dependencies above. Run from this directory so [proj.py](proj.py) is available. The first run used host networking. The second used a container with only loopback networking and hostname `localhost`.

```bash
export PYTHONPATH="/tmp/suite/python:$PYTHONPATH"
export OMP_NUM_THREADS=2 TORCH_USE_RTLD_GLOBAL=1
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_EXEC_TIMEOUT=68
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEP_GEMM_JIT_CACHE_DIR=$(mktemp -d)
HCCL_CONNECT_TIMEOUT=600 torchrun --standalone --nproc-per-node=8 r2-edge.py
```

For the historical row order, use the same exports and a fresh cache.

```bash
export DEEP_GEMM_JIT_CACHE_DIR=$(mktemp -d)
HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=120 torchrun --master-addr=127.0.0.1 --master-port=29675 --nproc-per-node=8 edge.py
```
