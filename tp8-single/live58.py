import asyncio
import contextlib
import hashlib
import inspect
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch_npu
from PIL import Image
from safetensors import safe_open

mode = os.environ["MODE"]
tag = os.environ["TAG"]
dst = Path(os.environ["RESULTS"])
root = Path(os.environ["WEIGHTS"])
torch.set_default_dtype(torch.bfloat16)
print(mode, tag, torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__)
rank = int(os.environ["LOCAL_RANK"])
os.sched_setaffinity(0, range((rank // 2) * 80, (rank // 2 + 1) * 80))
torch.npu.set_device(rank)
index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())[
    "weight_map"
]


def weights():
    for key, path in index.items():
        if key.startswith(("vision.", "aligner.", "image_")):
            with safe_open(root / path, framework="pt") as f:
                yield key, f.get_tensor(key)


def read(k):
    return (Path(os.environ["IMAGES"]) / k).read_bytes()


cat, dog, large, wide, square, odd = [
    read(k + ".jpeg") for k in ("cat", "dog", "large", "wide", "square", "odd")
]
cases = {
    "single": [cat],
    "dog": [dog],
    "png": [read("cat.png")],
    "odd": [odd],
    "pair": [cat, dog],
    "triple": [cat, dog, cat],
    "large": [large],
    "largepng": [read("large.png")],
    "bigpair": [large, square],
    "mixed": [large, dog, wide],
}


def init_sg():
    import ctypes

    ctypes.CDLL(
        str(Path(torch.__file__).parent / "lib/libtorch_python.so"),
        mode=ctypes.RTLD_GLOBAL,
    )
    import _multimodal

    sys.modules["sglang.srt.rust_extensions._multimodal"] = _multimodal
    from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config
    from sglang.srt.environ import envs
    from sglang.srt.model_loader.deepseek_v4_names import (
        remap_weight_name_to_dpsk_hf_format,
    )
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as LM

    if mode == "base":
        from sglang.srt.models.deepseek_v41_vit import Aligner, ViT
    else:
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            AscendAligner as Aligner,
        )
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            AscendViT as ViT,
        )
    from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
    from sglang.srt.runtime_context import get_parallel, publish
    from sglang.srt.server_args import ServerArgs
    from transformers import PretrainedConfig, PreTrainedTokenizerFast

    args = ServerArgs(
        model_path="dummy",
        device="npu",
        image_processor_backend="auto",
        mm_process_config={},
        mm_preprocess_cache_size_mb=0,
    )
    server_args = args
    publish(args, role="test")
    ctx.enter_context(get_parallel().override(tp_group=None, tp_size=1, tp_rank=0))
    cfg = normalize_deepseek_v41_config(json.loads((root / "config.json").read_text()))
    if rank == 0:
        (dst / "vision_config.json").write_text(
            json.dumps(
                {
                    k: v
                    for k, v in cfg.items()
                    if k.startswith("vision_") or k == "hidden_size"
                }
            )
        )
    args = NS(**cfg, dim=cfg["hidden_size"])
    model = NS(config=args, vision=ViT(args), aligner=Aligner(args))
    state = {remap_weight_name_to_dpsk_hf_format(k): v for k, v in weights()}
    for key in ("vision", "aligner"):
        sub = getattr(model, key)
        sub.load_state_dict(
            {k[len(key) + 1 :]: v for k, v in state.items() if k.startswith(key + ".")}
        )
        sub.eval().npu()
    for key in ("image_start", "image_newline", "image_end"):
        setattr(model, key, state[key].npu())
    print(
        "loaded",
        len(state),
        type(model.vision.blocks[0].attn),
        hashlib.sha256(Path(inspect.getfile(LM)).read_bytes()).hexdigest(),
    )
    tok = PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"))
    config = PretrainedConfig(**cfg, dim=cfg["hidden_size"])
    with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(
        mode in ["pr", "prep", "graph", "serial", "norotary", "nonorm", "nogate"]
    ):
        proc = DeepseekV41ImageProcessor(config, server_args, tok, "default")
        proc._share_patches = False
    print("backend", proc.preprocess_backend)
    assert proc.preprocess_backend == ("rust" if mode == "base" else "npu")

    async def prepare(imgs):
        batch = await proc.process_mm_data_async(
            imgs, [13] * 64 + [config.image_token_id] + [13] * 64, None
        )
        return batch.mm_items

    def encode(data, **kw):
        return LM.get_image_feature(model, data, **kw)

    return prepare, encode, model


async def probe():
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group("hccl", timeout=timedelta(seconds=720))
    cpu = dist.new_group(backend="gloo")
    os.environ.update(
        SGLANG_NPU_VIT_FUSION=str(1), SGLANG_NPU_VIT_GRAPH_CAPACITY=str(0)
    )
    prep, encode, m = init_sg()
    from functools import partial

    from sglang.srt.hardware_backend.npu.dsv4 import vision as vv
    from sglang.srt.hardware_backend.npu.dsv4.vision_inputs import encode_image_spans

    enc = partial(encode_image_spans, m)
    g = NS(
        device_group=dist.group.WORLD,
        cpu_group=cpu,
        rank_in_group=rank,
        world_size=dist.get_world_size(),
    )

    def sync():
        torch.npu.synchronize()
        dist.barrier(group=cpu)

    from unittest.mock import patch

    from sglang.srt.hardware_backend.npu.graph_runner import dsv41_vit_graph as vg

    size = g.world_size
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=NS(attn_tp_size=size),
        ),
        patch(
            "sglang.srt.runtime_context.get_mm",
            return_value=NS(mm_enable_dp_encoder=True),
        ),
    ):
        vv.warmup_vision_padding(m.vision)
    first = torch.ones(1, device=m.image_start.device)
    dist.all_reduce(first)
    sync()
    print(
        "runner",
        size,
        m.vision.graph_runner.capacity,
        m.vision.fused_blocks,
        flush=True,
    )
    assert m.vision.fused_blocks and not m.vision._use_rotary_mul

    def sample(w, h):
        out = io.BytesIO()
        Image.open(io.BytesIO(large)).resize((w, h)).save(
            out, format="JPEG", quality=91
        )
        return out.getvalue()

    import importlib.util

    def loadref(name):
        spec = importlib.util.spec_from_file_location(
            "old" + name, str(Path(os.environ["REFERENCE"]) / (name + "57.py"))
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    old = loadref("ref")
    base_func = loadref("blocks").forward_vision_blocks
    new_func = m.vision.fused_blocks
    g.broadcast = lambda tensor, src: dist.broadcast(
        tensor, src=src, group=g.device_group
    )
    from sglang.srt.hardware_backend.npu.dsv4.vision_inputs import get_fixed_image_spans
    from sglang.srt.managers import mm_schedule as ms

    ms.init_mm_embedding_cache(0)
    assert size == 8
    eager = vv._can_shard_eagerly
    assert vv._uneven_gather() is not None and vv._head_exchange(size) is not None

    def expanded(patches, world):
        return world == 8 and patches >= 48 * 48

    rows = []
    for key, raw in [
        ("cat", cat),
        ("dog", dog),
        ("png", cases["png"][0]),
        ("sm", sample(448, 448)),
        ("r48", sample(672, 672)),
        ("med", sample(756, 644)),
        ("odd", sample(714, 714)),
        ("r52", sample(728, 728)),
    ]:
        data = await prep([raw])
        for item in data:
            item.set_pad_value()
        h, w = vv.get_vit_grid(data[0])
        if rank == 0:
            print("BEGIN", key, h, w, flush=True)
        m.vision.fused_blocks = base_func
        m.vision.graph_runner = vg.DSV41VisionGraphCache(0)
        ref = enc(data)[0].clone()
        ns = [len(ref)]
        sync()
        arms = [0, 1, 2, 3]
        if 48 * 48 <= h * w < 52 * 52:
            arms.append(4)
        runners = [vg.DSV41VisionGraphCache(int(k in (2, 3))) for k in range(5)]

        def run(data, k):
            vv._can_shard_eagerly = expanded if k == 4 else eager
            variant = 1 if k == 4 else k % 2
            m.vision.fused_blocks = (base_func, new_func)[variant]
            m.vision.graph_runner = runners[k]
            parallel = partial((old, vv)[variant].encode_images_parallel, g, m)
            spans = get_fixed_image_spans(
                encode,
                [NS(mm_items=data)],
                [0],
                [len(ref) + 128],
                m.image_start.device,
                hidden_size=m.config.hidden_size,
                encode_misses=parallel,
            )
            assert len(spans) == 1 and spans[0][0] == 64
            return spans[0][1]

        for j in range(48):
            for k in arms if j % 2 == 0 else reversed(arms):
                sync()
                start = time.perf_counter_ns()
                dt = await prep([raw])
                for item in dt:
                    item.set_pad_value()
                y = run(dt, k)
                torch.npu.synchronize()
                elapsed = (time.perf_counter_ns() - start) * 1e-6
                diff = int((y != ref).sum())
                rows.append(
                    dict(
                        key=key,
                        rep=j,
                        arm=k,
                        ms=elapsed,
                        diff=diff,
                        graph=len(runners[k].shard_graphs),
                    )
                )
                if diff and j in [0, 6, 7, 8]:
                    print("DIFF", rank, key, k, j, diff, flush=True)
        if rank == 0:
            print(
                "RESULT",
                key,
                [
                    (
                        k,
                        round(
                            statistics.median(
                                x["ms"]
                                for x in rows
                                if x["key"] == key and x["rep"] >= 8 and x["arm"] == k
                            ),
                            3,
                        ),
                        len(runners[k].shard_graphs),
                    )
                    for k in arms
                ],
                flush=True,
            )
        (dst / f"{tag}-{rank}.json").write_text(json.dumps(rows))
        sync()
        for runner in runners:
            runner.clear()
    sync()
    dist.destroy_process_group()
    print("COMPLETE", rank, flush=True)


with contextlib.ExitStack() as ctx, torch.no_grad():
    asyncio.run(probe())
