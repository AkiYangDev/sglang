import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch_npu
from safetensors import safe_open

mode = os.environ["MODE"]
tag = os.environ["TAG"]
dst = Path(os.environ["RESULTS"])
dst.mkdir(exist_ok=True)
root = Path(os.environ["MODEL_PATH"])
torch.set_default_dtype(torch.bfloat16)
print(
    mode,
    tag,
    torch.npu.get_device_name(int(os.environ["LOCAL_RANK"])),
    torch.__version__,
    torch_npu.__version__,
)
rank = int(os.environ["LOCAL_RANK"])
base = (288 if rank < 4 else 96) + 24 * (rank % 4)
os.sched_setaffinity(0, range(base, base + 24))
torch.npu.set_device(rank)
index = json.loads(
    (root / os.getenv("INDEX_FILE", "model.safetensors.index.json")).read_text()
)["weight_map"]


def weights():
    for key, path in index.items():
        if key.startswith(("vision.", "aligner.", "image_")):
            with safe_open(root / path, framework="pt") as f:
                yield key, f.get_tensor(key)


def read(k):
    return (Path(os.environ["IMAGE_DIR"]) / k).read_bytes()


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
    from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config
    from sglang.srt.environ import envs
    from sglang.srt.model_loader.deepseek_v4_names import (
        remap_weight_name_to_dpsk_hf_format,
    )
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as LM
    from sglang.srt.rust_extensions import _multimodal  # noqa: F401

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
        mode
        in ["local", "pr", "prep", "graph", "serial", "norotary", "nonorm", "nogate"]
    ):
        proc = DeepseekV41ImageProcessor(config, server_args, tok, "default")
        proc._share_patches = False
    print("backend", proc.preprocess_backend)

    async def prepare(imgs):
        batch = await proc.process_mm_data_async(
            imgs, [13] * 64 + [config.image_token_id] * len(imgs) + [13] * 64, None
        )
        return batch.mm_items

    def encode(data, **kw):
        return LM.get_image_feature(model, data, **kw)

    return prepare, encode, model


from torch_npu import profiler as pf


def capture(label):
    conf = pf._ExperimentalConfig(
        profiler_level=pf.ProfilerLevel.Level1,
        export_type=[pf.ExportType.Db, pf.ExportType.Text],
    )
    return pf.profile(
        schedule=pf.schedule(wait=0, warmup=1, active=1, repeat=1),
        activities=[pf.ProfilerActivity.CPU, pf.ProfilerActivity.NPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        experimental_config=conf,
        on_trace_ready=pf.tensorboard_trace_handler(str(dst / label)),
    )


def signature(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def init_vl():
    torch.set_default_dtype(torch.float32)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_ascend.utils import register_ascend_customop

    c = VllmConfig()
    ctx.enter_context(set_current_vllm_config(c))
    register_ascend_customop(c)
    from vllm.config.multimodal import MultiModalConfig
    from vllm.models.deepseek_v41.common.mm_preprocess import DeepseekV4VLProcessor
    from vllm.models.deepseek_v41.common.vl_cudagraph import (
        DeepseekV4VLEncoderCudaGraphMixin,
    )
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm_ascend.models.deepseek_v41.vision import (
        DeepseekV41Aligner,
        DeepseekV41ViT,
    )
    from vllm_ascend.models.deepseek_v41.vl_model import (
        AscendDeepseekV41ForCausalLM as VL,
    )

    print(
        "source",
        inspect.getfile(DeepseekV41ViT),
        inspect.getfile(VL),
        inspect.getfile(DeepseekV4VLProcessor),
    )

    class Encoder(DeepseekV4VLEncoderCudaGraphMixin, torch.nn.Module):
        get_encoder_cudagraph_config = VL.get_encoder_cudagraph_config
        _encode_image = VL._encode_image
        _build_image_span = VL._build_image_span
        _process_image_input = VL._process_image_input

        def __init__(self):
            super().__init__()
            cfg = NS(**json.loads((dst / "vision_config.json").read_text()))
            self.config = cfg
            self.multimodal_config = MultiModalConfig(
                limit_per_prompt={"image": 3, "video": 0}
            )
            self.vision = DeepseekV41ViT(cfg).bfloat16()
            self.aligner = DeepseekV41Aligner(cfg).bfloat16()
            for key in ("image_start", "image_newline", "image_end"):
                setattr(
                    self,
                    key,
                    torch.nn.Parameter(
                        torch.empty(cfg.hidden_size, dtype=torch.float32)
                    ),
                )
            state = dict(weights())
            self.load_state_dict(state, strict=True)
            self.eval().npu()
            print("loaded", len(state), type(self.vision.blocks[0].attn))

    torch.set_default_dtype(torch.bfloat16)
    model = Encoder()
    from vllm.triton_utils import HAS_TRITON

    print(
        "TRITON",
        HAS_TRITON,
        "OPS",
        [(n, type(q).__name__) for n, q in model.vision.blocks[0].named_modules()],
    )
    io = ImageMediaIO()
    proc = DeepseekV4VLProcessor(model.config)
    from concurrent.futures import ThreadPoolExecutor

    pool = ctx.enter_context(ThreadPoolExecutor(4))

    def decode(b):
        return io.load_bytes(b).media

    async def prepare(imgs):
        ims = list(pool.map(decode, imgs)) if len(imgs) > 1 else [decode(imgs[0])]
        return dict(proc(images=ims))

    def encode(data):
        return model._process_image_input(
            **{k: v.npu() if k in ("types", "patches") else v for k, v in data.items()}
        )

    return prepare, encode, model


from datetime import timedelta

import torch.distributed as dist


async def trial():
    dist.init_process_group("hccl", timeout=timedelta(seconds=240))
    cpu = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
    g = NS(
        device_group=dist.group.WORLD,
        cpu_group=cpu,
        rank_in_group=rank,
        world_size=dist.get_world_size(),
    )
    g.broadcast = lambda tensor, src: dist.broadcast(
        tensor, src=src, group=g.device_group
    )
    t = torch.ones(1, device="npu")
    dist.all_reduce(t)
    assert float(t) == 8
    prep, enc, m = init_vl() if mode == "vl" else init_sg()
    if mode != "vl":
        from sglang.srt.hardware_backend.npu.dsv4 import vision as vv

        assert m.vision.fused_blocks and not m.vision.graph_runner.capacity
        vv.warmup_vision_padding(m.vision)

    def sync():
        torch.npu.synchronize()
        dist.barrier(group=cpu)

    def encode(data):
        if mode == "vl" or mode == "local":
            return enc(data)
        for x in data:
            x.set_pad_value()
        return vv.encode_images_parallel(
            g, m, enc, data, [x.offsets[0][1] - x.offsets[0][0] + 1 for x in data]
        )

    rec = {}
    for key, raw in cases.items():
        sync()
        ref = torch.cat(list(enc(await prep(raw)))).clone()
        row = rec[key] = dict(ref=signature(ref), raw=[])
        for i in range(28):
            sync()
            start = time.perf_counter_ns()
            data = await prep(raw)
            mid = time.perf_counter_ns()
            ys = encode(data)
            torch.npu.synchronize()
            end = time.perf_counter_ns()
            if i >= 8:
                row["raw"].append(
                    [(mid - start) / 1e6, (end - mid) / 1e6, (end - start) / 1e6]
                )
            if i in (0, 27):
                x = torch.cat(list(ys))
                assert torch.isfinite(x).all()
                row.update(
                    lens=[len(y) for y in ys],
                    sha=signature(x),
                    diff=int((x != ref).sum()),
                    max_abs=float((x - ref).abs().max()),
                )
                if not rank and i == 0:
                    print("VERIFY", key, row["diff"], row["max_abs"], flush=True)
        (dst / f"{tag}-{rank}.json").write_text(json.dumps(rec))
        if not rank:
            print("DONE", key, statistics.median(x[-1] for x in row["raw"]), flush=True)
    sync()
    if tag in ("sg8", "vl8"):
        with capture(tag) if rank == 0 else contextlib.nullcontext() as prof:
            for _ in range(2):
                for key in ["single", "triple", "large", "mixed"]:
                    for j in range(3):
                        sync()
                        with torch.profiler.record_function(f"{tag}_{key}_{j}"):
                            with torch.profiler.record_function("host_prepare"):
                                data = await prep(cases[key])
                            with torch.profiler.record_function("vision_sync"):
                                ys = encode(data)
                                torch.npu.synchronize()
                if not rank:
                    prof.step()
    sync()
    dist.destroy_process_group()
    print("COMPLETE", rank)


with contextlib.ExitStack() as ctx, torch.no_grad():
    asyncio.run(trial())
