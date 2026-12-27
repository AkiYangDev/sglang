import ctypes
import datetime
import hashlib
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import torch

# Load torch symbols before importing the Ascend extension wheel.
ctypes.CDLL(
    str(Path(torch.__file__).parent / "lib/libtorch_python.so"), mode=ctypes.RTLD_GLOBAL
)

import torch.distributed as dist
import torch_npu
from safetensors import safe_open
from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config
from sglang.srt.hardware_backend.npu.dsv4 import vision as vis
from sglang.srt.hardware_backend.npu.dsv4.vision_inputs import encode_image_spans
from sglang.srt.hardware_backend.npu.dsv4.vision_tower import AscendAligner as Aligner
from sglang.srt.hardware_backend.npu.dsv4.vision_tower import AscendViT as ViT
from sglang.srt.model_loader.deepseek_v4_names import (
    remap_weight_name_to_dpsk_hf_format as remap,
)
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs

rank = int(sys.argv[1])
torch.npu.set_device(rank)
torch.set_num_threads(1)
DEVICE = "npu"
root = Path(os.environ["VISION_MODEL"])
args = ServerArgs(model_path=str(root), mm_attention_backend="ascend_attn")
args.resolve_once()
publish(args, role="scheduler")
cfg = normalize_deepseek_v41_config(json.loads((root / "config.json").read_text()))
cfg["dim"] = cfg["hidden_size"]
conf = NS(**cfg, to_dict=lambda: cfg)


@torch.inference_mode()
def test():
    torch.manual_seed(1214)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device(f"npu:{rank}"):
        vision = ViT(conf).eval()
        aligner = Aligner(conf).eval()
    torch.set_default_dtype(torch.float32)
    index = json.loads(
        (
            root
            / (
                "model.safetensors.index.json"
                if (root / "model.safetensors.index.json").exists()
                else "quant_model_weights.safetensors.index.json"
            )
        ).read_text()
    )["weight_map"]
    keys = [k for k in index if k.startswith(("vision.", "aligner.", "image_"))]
    state = {}
    for file in sorted({index[k] for k in keys}):
        with safe_open(str(root / file), framework="pt", device="cpu") as f:
            for k in keys:
                if index[k] == file:
                    state[remap(k)] = f.get_tensor(k)
    print("tensors", len(state), [k for k in state if k.startswith("image_")])
    for weight_prefix, model in [("vision.", vision), ("aligner.", aligner)]:
        print(
            weight_prefix,
            model.load_state_dict(
                {
                    k.removeprefix(weight_prefix): v
                    for k, v in state.items()
                    if k.startswith(weight_prefix)
                },
                strict=True,
            ),
        )
    a, n, e = [
        state[name].to(device=DEVICE, dtype=torch.bfloat16).view(-1)
        for name in ("image_start", "image_newline", "image_end")
    ]
    assert len(state) == 266
    del state
    owner = NS(
        vision=vision,
        aligner=aligner,
        config=conf,
        image_start=a,
        image_newline=n,
        image_end=e,
        use_data_parallel=False,
    )

    rng = torch.Generator().manual_seed(1214)

    def make(i, h, w):
        x = torch.randn(
            h * w, 3 * conf.vision_patch_size**2, generator=rng, dtype=torch.bfloat16
        ).npu()
        return NS(
            cache_key=bytes([i + 1]) * 16,
            feature=x,
            model_specific_data={"n_vit_h": h, "n_vit_w": w},
            reconstruct=lambda index: None,
        )

    size = int(os.environ["WORLD"])
    tag = os.environ["TAG"]
    grids = [(34, 46), (46, 34), (80, 100), (85, 93), (100, 80)]
    pics = [make(i, *g) for i, g in enumerate(grids)]
    dist.init_process_group(
        "gloo",
        init_method="file://" + os.environ["STORE"],
        rank=rank,
        world_size=size,
        timeout=datetime.timedelta(seconds=120),
    )
    hccl = dist.new_group(
        list(range(size)), backend="hccl", timeout=datetime.timedelta(seconds=120)
    )
    g = NS(
        world_size=size,
        rank_in_group=rank,
        cpu_group=dist.group.WORLD,
        device_group=hccl,
        broadcast=partial(dist.broadcast, group=hccl),
    )
    enc = partial(encode_image_spans, owner)
    ref = [enc([p])[0].clone() for p in pics]

    def digest(x):
        return hashlib.sha256(x.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

    sig = [digest(x) for x in ref]
    peers = [None] * size
    dist.all_gather_object(peers, sig)
    assert all(x == sig for x in peers)
    graph = getattr(vision, "graph_runner", None)
    print("HASH", json.dumps(sig))
    print(
        "SPANS",
        [len(x) for x in ref],
        "arch",
        torch.npu.get_device_name(rank),
        "fused",
        getattr(vision, "fused_blocks", None) is not None,
    )
    if os.environ.get("SGLANG_NPU_VIT_GRAPH_CAPACITY") == "6":
        assert vision.fused_blocks is not None and graph.capacity == 6

    def run(label, req, local, loops):
        spans = [len(ref[i]) for i in req]
        items = [pics[i] for i in local]
        layout = vis._query_shard_layout(owner, [len(x.feature) for x in items], size)
        print("PLAN", label, layout, flush=True)
        if label.split("-")[0] in ("aligned", "uneven", "transpose"):
            assert layout
        timings = []
        states = []
        for step in range(loops):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            out = vis.encode_images_parallel(g, owner, enc, items, spans)
            torch.npu.synchronize()
            timings.append(round((time.perf_counter() - start) * 1000, 3))
            if graph is not None:
                states.append([len(graph.graphs), len(graph.shard_graphs)])
            assert len(out) == len(local)
            for x, k in zip(out, local, strict=True):
                torch.testing.assert_close(x, ref[k], rtol=0, atol=0)
            if len(out) > 1:
                assert len({x.untyped_storage().data_ptr() for x in out}) == len(out)
        print(
            "HBM",
            label,
            torch.npu.max_memory_allocated(),
            torch.npu.max_memory_reserved(),
            torch.npu.memory_reserved(),
        )
        print("OK", label, json.dumps({"times": timings, "states": states}), flush=True)

    # Each arm starts with an empty graph cache. Keep the communicator alive.
    if os.environ["TRIAL"] == "abba":
        select_gather = vis._uneven_gather
        assert select_gather() is None
        native = select_gather(for_graph=True)
        print("IMPL", native.__name__)
        assert native is torch_npu.distributed.all_gather_into_tensor_uneven
        for label, idx in [("aligned", [2]), ("uneven", [3]), ("mixed", [0, 2, 1])]:
            for j, arm in enumerate("ABBA"):
                torch.npu.synchronize()
                if graph is not None:
                    graph.clear()
                vis._uneven_gather = (lambda **_: None) if arm == "A" else select_gather
                torch.npu.reset_peak_memory_stats()
                run(f"{label}-{j}-{arm}", idx, idx, 16)
    else:
        for label, idx in [
            ("pair", [1, 0]),
            ("aligned", [2]),
            ("uneven", [3]),
            ("transpose", [4]),
            ("mixed", [0, 2, 1]),
            ("two-large", [2, 3]),
        ]:
            run(label, idx, idx, 16 if label not in ("transpose", "two-large") else 4)
        run("no-miss", [2], [] if not rank else [2], 4)
        run("partial", [1, 0], [rank % 2], 2)
        run("reversed", [1, 0], [rank % 2, 1 - rank % 2], 2)
        run("different-grids", [2, 4], [2] if rank % 2 else [4], 2)
        run("rejoin", [2], [2], 3)
        if os.environ.get("SGLANG_NPU_VIT_GRAPH_CAPACITY") == "6":
            dist.barrier()
            assert len(graph.shard_graphs) >= 2
            if rank == 1:
                graph.shard_graphs.clear()
            run("recapture", [2], [2], 7)
            assert graph.shard_graphs
            graph.clear()
            assert not (
                graph.shard_graphs or graph.graphs or graph.seen or graph._eager_grids
            )
            run("after-clear", [3], [3], 5)
            assert len(graph.shard_graphs) == 1
            graph.clear()
    torch.npu.synchronize()
    dist.barrier()
    dist.destroy_process_group()
    print("PASS", tag, size, rank, flush=True)


test()
