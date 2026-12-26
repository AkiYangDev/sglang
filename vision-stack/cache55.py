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

    return prepare, encode, model, proc


async def test():
    from safetensors.torch import load_file
    from sglang.srt.managers import mm_schedule as ms
    from sglang.srt.multimodal.deepseek_v41_image_processing import patchify_image

    prep, encode, model, proc = init_sg()
    calls = []
    out = {}

    def save(name, unit, raw, **info):
        out[name] = dict(unit=unit, raw=raw, p50=statistics.median(raw), **info)
        print(name, out[name]["p50"], info, flush=True)
        (dst / (tag + ".json")).write_text(json.dumps(out))

    class Encoder:
        defer_mm_feature_move = mode == "pr"

        def get_image_feature(self, items):
            calls.append(len(items))
            return encode(items)

    cb = Encoder().get_image_feature
    device = torch.device("npu:0")

    def req(items, i=0):
        return ms.PerImageRequestInfo(
            i, items, [x.offsets[0] for x in items], 0, items[-1].offsets[0][1] + 2
        )

    def run(reqs, **kw):
        d = ms._batch_encode_per_image_misses(cb, reqs, device, **kw)
        return [ms._assemble_per_image_chunk(r, d) for r in reqs]

    def sync():
        torch.npu.synchronize()

    refs = [
        load_file(str(dst / ("ref53-" + k + ".safetensors")))["out"].bfloat16().npu()
        for k in ("single", "dog", "odd")
    ]
    for name, n, seq, warm in [
        ("cold_ABA", 1, [0, 1, 0], 0),
        ("partial_ABA", 1, [0, 1, 0], 1),
        ("hot_ABA", 1, [0, 1, 0], 2),
        ("cold_8xABC", 8, [0, 1, 2], 0),
        ("hot_8xABC", 8, [0, 1, 2], 3),
        ("hot_32xABC", 32, [0, 1, 2], 3),
    ]:
        imgs = [[cat, dog, odd][i] for i in seq]
        groups = [req(await prep(imgs), i) for i in range(n)]
        for g in groups:
            for item in g.items:
                item.set_pad_value()
        assert len({it.cache_key for g in groups for it in g.items}) == len(set(seq))
        ms.init_mm_embedding_cache(256 * 1024**2)

        def seed():
            ms.clear_mm_embedding_cache()
            if warm:
                run([req(groups[0].items[:warm])])

        seed()
        if warm == 1:
            a = ms.embedding_cache.get_single(groups[0].items[0].cache_key)
        missing = len(set(seq)) - warm
        raw = []
        for j in range(24 if missing else 130):
            if missing:
                ms.clear_mm_embedding_cache()
                if warm:
                    ms.embedding_cache.set(groups[0].items[0].cache_key, a)
            calls.clear()
            sync()
            t = time.perf_counter_ns()
            y = run(groups)
            sync()
            dt = (time.perf_counter_ns() - t) / 1e6
            assert calls == ([missing] if missing else []), calls
            if j in (0, 23, 129):
                for g in y:
                    for z, idx in zip(g, seq, strict=True):
                        torch.testing.assert_close(
                            z, refs[idx], atol=0, rtol=0, check_dtype=False
                        )
            if j >= (4 if missing else 10):
                raw.append(dt)
        save(name, "ms", raw, encoded=missing, requests=n)
        if name == "hot_ABA":
            if mode == "pr":
                seen = []
                run(groups, encode_misses=lambda items: seen.append(len(items)) or [])
                assert seen == [0]
                print("EMPTY_CALLBACK_OK")
            r = groups[0]
            start, end = r.items[1].offsets[0]
            r.extend_prefix_len = start + 12
            r.extend_seq_len = end - start - 22
            (z,) = run([r])[0]
            assert torch.equal(z, refs[1][12:-11])
            print("CHUNK_OK")
    for count in [128, 32768, 131072]:
        ids = (
            [13] * (count // 2) + [proc.hf_config.image_token_id] + [13] * (count // 2)
        )
        raw = []
        for j in range(50):
            t = time.perf_counter_ns()
            batch = await proc.process_mm_data_async([cat], ids, None)
            dt = (time.perf_counter_ns() - t) / 1e6
            assert batch.mm_items[0].offsets == [(count // 2, count // 2 + 205)]
            if j >= 10:
                raw.append(dt)
        save("prompt_" + str(count), "ms", raw)
    import copy

    pil = copy.copy(proc)
    pil.preprocess_backend = "cpu"
    pil.cpu_patchify = patchify_image
    if hasattr(pil, "_npu"):
        pil._npu = None
    for key, img in [("small", cat), ("large", large)]:
        im = Image.open(io.BytesIO(img)).convert("RGB")
        entry = NS(
            media=im,
            retain=True,
            content_digest=hashlib.sha256(img).digest(),
            artifact_key="sha256:" + hashlib.sha256(img).hexdigest(),
        )
        raw = []
        for j in range(48):
            t = time.perf_counter_ns()
            (ar,) = pil.prepare_artifact_batch([entry])
            dt = (time.perf_counter_ns() - t) / 1e6
            if j >= 8:
                raw.append(dt)
        save(
            "pil_" + key,
            "ms",
            raw,
            dtype=str(ar.feature.dtype),
            sha=hashlib.sha256(
                ar.feature.contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest(),
        )


with contextlib.ExitStack() as ctx, torch.no_grad():
    asyncio.run(test())
