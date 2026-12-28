"""Exercise the real MTE gather against selected DS1214 rows, including graph replay."""

import json
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.multiprocessing as mp

WORLD = 4
LAYERS = (1, 14)
COLS = 24
DIM = 256
SHARD_ROWS = 16384


def checkpoint_rows(layer, size):
    stem = f"layers.{layer}.engram.embed."
    root = Path("/weights")
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(suffix):
        with (root / index[stem + suffix]).open("rb") as src:
            length = struct.unpack("<Q", src.read(8))[0]
            spec = json.loads(src.read(length))[stem + suffix]
            n, stride = spec["shape"]
            pages = bytearray()
            for part in range(WORLD):
                count = min(SHARD_ROWS, size - part * SHARD_ROWS)
                first = round((n - count) * part / (WORLD - 1))
                src.seek(8 + length + spec["data_offsets"][0] + first * stride)
                pages.extend(src.read(count * stride))
            return torch.frombuffer(pages, dtype=torch.uint8).view(size, stride)

    return read("weight"), read("scale")


def worker(rank, barrier, mode):
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    import sglang.srt.hardware_backend.npu.modules.engram_offload as off

    device = torch.device(f"npu:{rank}")
    sizes = (WORLD * SHARD_ROWS, WORLD * SHARD_ROWS - 2)
    layout = off.EngramLayout(
        max_ngram_size=3,
        layer_ids=LAYERS,
        num_embeddings=sizes,
        primes=(),
        n_heads=12,
        head_dim=DIM,
    )
    pool = off.EngramPoolConfig(
        offload_scales=mode == "packed", timeout_seconds=90
    )
    runtime = SimpleNamespace(
        offload=SimpleNamespace(engram_config=SimpleNamespace(pool=pool)),
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=2))
        ),
    )
    config = {
        "get_exec": lambda: runtime,
        "get_parallel": lambda: SimpleNamespace(pp_size=1,tp_size=WORLD,dp_size=1,nnodes=1),
        "get_schedule": lambda: SimpleNamespace(chunked_prefill_size=1024),
        "max_speculative_num_draft_tokens": lambda: 1,
    }
    results = []
    with patch.multiple(off, **config):
        for layer, size in zip(LAYERS, sizes):
            backend = off.NpuEngramOffloadBackend(layout, DIM, layer)
            module = torch.nn.Module()
            with torch.device(device):
                backend.install_params(module)
            values, scales = checkpoint_rows(layer, size)
            module.weight.weight_loader(module.weight, values.view(torch.float8_e4m3fn))
            module.scale.weight_loader(module.scale, scales)
            backend.finish_load(f"test-layer-{layer}")
            stride = backend._table.entry_bytes
            assert stride == (288 if mode == "packed" else 256)
            # Reference uses the original device-table arithmetic on checkpoint values.
            weights = values.to(device)
            scale_lut = scales.to(device)

            def reference(ids, weights=weights, scale_lut=scale_lut):
                codes = (
                    weights[ids]
                    .view(torch.float8_e4m3fn)
                    .float()
                    .unflatten(-1, (-1, 32))
                )
                exponents = off._e8m0_to_float(scale_lut[ids]).unsqueeze(-1)
                return (codes * exponents).flatten(-2).bfloat16()

            gen = torch.Generator().manual_seed(1214 + rank + 10 * layer)

            def inputs(n, size=size, gen=gen):
                # Match the strided per-layer slice in the model.
                idx = torch.randint(size, (n, 2, COLS), generator=gen)
                idx[0, 0, :10] = torch.tensor(
                    [
                        0,
                        0,
                        1,
                        size - 1,
                        SHARD_ROWS - 1,
                        SHARD_ROWS,
                        2 * SHARD_ROWS - 1,
                        2 * SHARD_ROWS,
                        3 * SHARD_ROWS - 1,
                        3 * SHARD_ROWS,
                    ]
                )
                return idx.to(device)[:, 0, :]

            for n in (1, 2, 622, 1024):
                ids = inputs(n)

                def verify(out, reference=reference, ids=ids):
                    torch.testing.assert_close(out, reference(ids), rtol=0, atol=0)

                verify(backend.gather(ids))
                graph = None
                if n <= 2:
                    stream = torch.npu.Stream(device=device)
                    stream.wait_stream(torch.npu.current_stream())
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        output = backend.gather(ids)
                    torch.npu.current_stream().wait_stream(stream)
                    for _ in range(3):
                        ids.copy_(inputs(n))
                        graph.replay()
                        verify(output)
                barrier.wait(timeout=120)
                elapsed = []
                for _ in range(12):
                    ids.copy_(inputs(n))
                    torch.npu.synchronize()
                    start = time.perf_counter_ns()
                    for _ in range(10):
                        if graph is None:
                            backend.gather(ids)
                        else:
                            graph.replay()
                    torch.npu.synchronize()
                    elapsed.append((time.perf_counter_ns() - start) / 10000)
                results.append(
                    dict(
                        rank=rank,
                        layer=layer,
                        tokens=n,
                        entry=stride,
                        graph=graph is not None,
                        us=elapsed,
                        exact=True,
                    )
                )
                del graph
                barrier.wait(timeout=120)
            if rank == 0:
                print(
                    mode,
                    "layer",
                    layer,
                    "exact BF16: 1, 2, 622, 1024; graph: 1, 2",
                    flush=True,
                )
        Path(f"/out/{mode}-{rank}.json").write_text(json.dumps(results))
        barrier.wait(timeout=120)


if __name__ == "__main__":
    mp.spawn(
        worker, args=(mp.get_context("spawn").Barrier(WORLD), sys.argv[1]), nprocs=WORLD
    )
    print("PASS", sys.argv[1], WORLD, "ranks")
