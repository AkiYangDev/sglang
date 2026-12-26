import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch_npu
from safetensors import safe_open

mode = os.environ["MODE"]
tag = os.environ["TAG"]
dst = Path(os.environ["RESULTS"])
root = Path(os.environ["WEIGHTS"])
torch.set_default_dtype(torch.bfloat16)
print(mode, tag, torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__)
rank = 0
os.sched_setaffinity(0, range(80))
torch.npu.set_device(0)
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
            imgs, [13] + [config.image_token_id, 13] * len(imgs), None
        )
        return batch.mm_items

    def encode(data, **kw):
        return LM.get_image_feature(model, data, **kw)

    return prepare, encode, model


async def trial():
    _, _, m = init_sg()
    from sglang.srt.hardware_backend.npu.dsv4 import vision as vv
    from sglang.srt.hardware_backend.npu.dsv4 import vision_tower as vt

    block = m.vision.blocks[1]
    torch.npu.manual_seed(37)
    top = vv.MIN_EAGER_SHARD_PATCHES_910C
    x = torch.randn(top, 1024, device="npu")
    heads = block.attn.num_attention_heads_per_partition
    q, k, v = [torch.randn(top, heads, 1024 // heads, device="npu") for _ in range(3)]
    records = []

    def att(y, n):
        return vt._attend(block.attn, y, k[:n], v[:n], [len(y)], [n])

    for size, low in [(8, 48**2)]:
        for n in range(low, top):
            lengths = vv._query_lengths(n, 1024, size)
            if not lengths:
                continue
            a = att(q[:n], n)
            b = block.mlp.w1(x[:n])
            off = 0
            ai = wi = 0
            for count in lengths:
                sl = slice(off, off + count)
                ai = ai + (a[sl] != att(q[sl], n)).sum()
                wi = wi + (b[sl] != vt._grouped_linear(block.mlp.w1, x[sl])).sum()
                off += count
            records.append((n, size, int(ai), int(wi)))
            if n % 250 == 0:
                print("CHECK", records[-1], flush=True)
        print(
            "RESULT",
            size,
            len(records),
            [r for r in records if r[2] or r[3]][:8],
            flush=True,
        )
        (dst / (tag + ".json")).write_text(json.dumps(records))
    print("COMPLETE")


with contextlib.ExitStack() as ctx, torch.no_grad():
    asyncio.run(trial())
