"""DS1214 JPEG-to-span benchmark on one Ascend NPU. Run each variant in a fresh process."""

import asyncio
import contextlib
import hashlib
import inspect
import io
import json
import os
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch_npu
from PIL import Image
from safetensors import safe_open

mode = os.environ["MODE"]
tag = os.environ["TAG"]
dst = Path(os.environ["OUT"])
dst.mkdir(parents=True, exist_ok=True)
sg = Path(os.environ["SG"])
root = Path(os.environ["WEIGHTS"])
torch.set_default_dtype(torch.bfloat16)
print(mode, tag, torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__)
assert torch.npu.device_count() == 1
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def weights():
    for key, path in index.items():
        if key.startswith(("vision.", "aligner.", "image_")):
            with safe_open(root / path, framework="pt") as f:
                yield key, f.get_tensor(key)


def raw(source, size):
    stream = io.BytesIO()
    Image.open(
        sg / "examples/frontend_language/quick_start/images" / (source + ".jpeg")
    ).convert("RGB").resize(size).save(stream, format="JPEG", quality=90)
    return stream.getvalue()


cat = raw("cat", (574, 424))
dog = raw("dog", (424, 574))
cases = {"single": [cat], "pair": [cat, dog], "large": [raw("cat", (2400, 1700))]}


def init_sg():
    import ctypes

    ctypes.CDLL(
        str(Path(torch.__file__).parent / "lib/libtorch_python.so"),
        mode=ctypes.RTLD_GLOBAL,
    )
    from sglang.srt.rust_extensions import load_rust_extension

    load_rust_extension("sglang.srt.rust_extensions._multimodal")
    from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config
    from sglang.srt.environ import envs
    from sglang.srt.model_loader.deepseek_v4_names import (
        remap_weight_name_to_dpsk_hf_format,
    )
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as LM
    from sglang.srt.models.deepseek_v41_vit import Aligner, ViT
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
    if mode != "base":
        assert model.vision.fused_blocks is not None
        if mode in ["plain", "prep"]:
            model.vision.fused_blocks = None
        # Diagnostic overrides in the isolated benchmark process only.
        from sglang.srt.hardware_backend.npu import vision_kernels as vk
        from sglang.srt.models.deepseek_v41_vit import apply_vision_rotary

        def ref_rope(proj, cos, sin, heads):
            rows = proj.shape[-2]
            q, k, v = proj.view(rows, 3, heads, -1).unbind(1)
            q, k = apply_vision_rotary(q, k, (cos, sin), None)
            return q.contiguous(), k.contiguous(), v.contiguous()

        def ref_norm(x, branch, norm, workspace):
            x = x + branch
            return x, norm(x)

        def ref_gate(x):
            gate, up = x.chunk(2, dim=-1)
            return torch.nn.functional.silu(gate) * up

        if mode == "norotary":
            vk.split_rotary = ref_rope
        if mode == "nonorm":
            vk.add_rms_norm = ref_norm
        if mode == "nogate":
            vk.silu_mul = ref_gate
        if mode == "serial":
            from sglang.srt.hardware_backend.npu import vision

            vision._MAX_PACKED_PATCHES = 0
        if mode == "graph":
            model.vision.graph_runner.capacity = 4

    async def prepare(imgs):
        batch = await proc.process_mm_data_async(
            imgs, [13] + [config.image_token_id, 13] * len(imgs), None
        )
        return batch.mm_items

    def encode(data):
        return LM.get_image_feature(model, data)

    return prepare, encode, model


def init_vl():
    torch.set_default_dtype(torch.float32)
    import runpy

    cfg = runpy.run_path(str(sg / "python/sglang/srt/configs/deepseek_v41.py"))[
        "normalize_deepseek_v41_config"
    ](json.loads((root / "config.json").read_text()))
    (dst / "vision_config.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in cfg.items()
                if k.startswith("vision_") or k == "hidden_size"
            }
        )
    )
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

    print("versions", version("vllm"), version("vllm-ascend"))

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


from torch_npu import profiler as pf


def capture(label):
    conf = pf._ExperimentalConfig(
        profiler_level=pf.ProfilerLevel.Level1,
        export_type=[pf.ExportType.Db, pf.ExportType.Text],
    )
    return pf.profile(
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


async def run_all():
    records = {}
    for case, images in cases.items():
        ref = None
        samples = []
        for i in range(25):
            torch.npu.synchronize()
            t = time.perf_counter_ns()
            data = await prepare(images)
            b = time.perf_counter_ns()
            ys = encode(data)
            torch.npu.synchronize()
            e = time.perf_counter_ns()
            if i >= 5:
                samples.append([(b - t) / 1e6, (e - b) / 1e6, (e - t) / 1e6])
            if i == 0:
                ref = [x.clone() for x in ys]
            if i == 24:
                for x, z in zip(ys, ref, strict=True):
                    assert torch.equal(x, z) and torch.isfinite(x).all()
        out = torch.cat([x.cpu() for x in ys])
        rows = [len(x) for x in ys]
        grids = []
        if mode == "vl":
            ps = data["patches"].cpu()
            grids = data["vit_grid"].tolist()
        else:
            pts = []
            for x in data:
                grids.append([int(x.n_vit_h), int(x.n_vit_w)])
                pp = x.feature
                if mode != "base":
                    from sglang.srt.hardware_backend.npu.vision_preprocess import (
                        materialize_image_npu,
                    )
                    from sglang.srt.multimodal.deepseek_v41_image_processing import (
                        GPU_PLAN_KEY,
                        UINT8_PATCHES_KEY,
                        normalize_patches,
                    )

                    if GPU_PLAN_KEY in x.model_specific_data:
                        pp = materialize_image_npu(
                            pp.npu(), x.model_specific_data[GPU_PLAN_KEY]
                        )
                    elif UINT8_PATCHES_KEY in x.model_specific_data:
                        pp = normalize_patches(pp.npu())
                pts.append(pp.cpu())
            ps = torch.cat(pts)
        times = [statistics.median(s) for s in zip(*samples)]
        rec = dict(
            case=case,
            mode=mode,
            inputs=[hashlib.sha256(b).hexdigest() for b in images],
            grid=grids,
            patches=signature(ps),
            output=signature(out),
            rows=rows,
            median=times,
            samples=samples,
        )
        from safetensors.torch import load_file, save_file

        dest = dst / (tag + "_" + case + ".safetensors")
        save_file(dict(out=out.contiguous(), patches=ps.contiguous()), str(dest))
        if mode != "base" and (dst / ("original_" + case + ".safetensors")).exists():
            ctrl = load_file(str(dst / ("original_" + case + ".safetensors")))
            assert ctrl["out"].shape == out.shape
            rec["patch_diff"] = int((ps != ctrl["patches"]).sum())
            rec["embed_diff"] = int((out != ctrl["out"]).sum())
            rec["cosine"] = torch.nn.functional.cosine_similarity(
                out.flatten().double(), ctrl["out"].flatten().double(), dim=0
            ).item()
        print(
            "BENCH",
            case,
            times,
            rows,
            rec.get("patch_diff"),
            rec.get("embed_diff"),
            rec.get("cosine"),
        )
        if mode == "graph":
            rec["cached_graphs"] = len(model.vision.graph_runner.graphs)
            print("graphs", rec["cached_graphs"])
        records[case] = rec
        (dst / (tag + ".json")).write_text(json.dumps(records, indent=2))
    if os.environ.get("CAPTURE", "1") == "1":
        print("PROFILE_START")
        with capture(tag):
            for case in ["single", "pair", "large"]:
                images = cases[case]
                with torch.profiler.record_function(tag + "_" + case):
                    with torch.profiler.record_function("JPEG_to_host_inputs"):
                        data = await prepare(images)
                    with torch.profiler.record_function("upload_ViT_aligner_span"):
                        ys = encode(data)
                        torch.npu.synchronize()

        print("PROFILE_END")
    print("SUCCESS", tag)


with contextlib.ExitStack() as ctx, torch.no_grad():
    prepare, encode, model = init_vl() if mode == "vl" else init_sg()
    asyncio.run(run_all())
