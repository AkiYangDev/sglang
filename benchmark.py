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
dst = Path(os.getenv("RESULTS", "results"))
dst.mkdir(exist_ok=True)
root = Path(os.environ["MODEL_PATH"])
torch.set_default_dtype(torch.bfloat16)
print(mode, tag, torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__)
rank = 0
torch.npu.set_device(0)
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
        mode in ["pr", "prep", "graph", "serial", "norotary", "nonorm", "nogate"]
    ):
        proc = DeepseekV41ImageProcessor(config, server_args, tok, "default")
        proc._share_patches = False
    print("backend", proc.preprocess_backend)

    async def prepare(imgs):
        batch = await proc.process_mm_data_async(
            imgs, [13] + [config.image_token_id, 13] * len(imgs), None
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


async def trial():
    from safetensors.torch import load_file, save_file

    prep, encode, model = init_vl() if mode == "vl" else init_sg()
    print(
        "loaded libs",
        sorted(
            {
                l.split()[-1]
                for l in Path("/proc/self/maps").read_text().splitlines()
                if "/libascendcl.so" in l or "/libopapi.so" in l
            }
        ),
    )
    rec = {}
    if mode != "vl":
        assert (
            bool(model.vision.fused_blocks)
            == (os.environ["SGLANG_NPU_VIT_FUSION"] == "1")
            and not model.vision.graph_runner.capacity
        )
        print("FUSION", bool(model.vision.fused_blocks))
    print("RUNTIME", mode, torch.get_num_threads(), flush=True)
    for case, imgs in cases.items():
        row = rec[case] = dict(
            hashes=[hashlib.sha256(x).hexdigest() for x in imgs], raw=[]
        )
        for i in range(28):
            torch.npu.synchronize()
            t = time.perf_counter_ns()
            d = await prep(imgs)
            p = time.perf_counter_ns()
            y = encode(d)
            torch.npu.synchronize()
            e = time.perf_counter_ns()
            if i >= 8:
                row["raw"].append([(p - t) / 1e6, (e - p) / 1e6, (e - t) / 1e6])
            if i == 0:
                ref = torch.cat(list(y)).clone()
                row.update(
                    lens=[len(z) for z in y], shape=list(ref.shape), sha=signature(ref)
                )
                assert len(y) == len(imgs) and torch.isfinite(ref).all()
        torch.testing.assert_close(ref, torch.cat(list(y)), rtol=0, atol=0)
        row["p50"] = list(map(statistics.median, zip(*row["raw"])))
        row["p95"] = sorted(t[-1] for t in row["raw"])[18]
        ref = ref.cpu().float()
        path = dst / ("reference-" + case + ".safetensors")
        if tag == "sg97":
            save_file({"out": ref}, str(path))
        elif path.exists():
            v = load_file(str(path))["out"]
            err = (ref - v).abs()
            row.update(
                diff=int((err != 0).sum()),
                max_abs=float(err.max()),
                mae=float(err.mean()),
                cos=float(
                    torch.nn.functional.cosine_similarity(
                        ref.double().flatten(), v.double().flatten(), dim=0
                    )
                ),
            )
        print(case, row["lens"], row["p50"], row.get("diff"), row.get("cos"))
        (dst / (tag + ".json")).write_text(json.dumps(rec))
    if tag.startswith("native") or tag.startswith("cand") or tag.endswith("rep"):
        print("DONE", tag)
        return
    with capture(tag) as prof:
        for _ in range(2):
            for case in ["single", "pair", "triple", "large", "mixed"]:
                for i in range(3):
                    with torch.profiler.record_function(f"{tag}_{case}_{i}"):
                        with torch.profiler.record_function("host_prepare"):
                            d = await prep(cases[case])
                        with torch.profiler.record_function("vision_sync"):
                            y = encode(d)
                            torch.npu.synchronize()
            prof.step()
    print("TRACE_OK", tag)


with contextlib.ExitStack() as ctx, torch.no_grad():
    asyncio.run(trial())
