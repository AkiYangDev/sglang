"""Paired CUDA check for SGLang PR 60711. Run in a fresh process."""
from pathlib import Path
from array import array
import asyncio
import base64
import io
import importlib.util
import json
import os
import statistics
import sys
from time import perf_counter_ns as clock

import torch
from PIL import Image
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from sglang.srt.managers.io_struct import TokenizedGenerateReqInput, msgpack_encode, msgpack_decode
from sglang.srt.managers.mm_utils import wrap_shm_features, unwrap_shm_features
from sglang.srt.multimodal.deepseek_v41_image_processing import GPU_PLAN_KEY, materialize_image_gpu
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors import deepseek_v41 as original
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.multimodal.transport.staged_shm import _sources
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

WARMUP = int(os.getenv("WARMUP", "6"))
PAIRS = int(os.getenv("PAIRS", "60"))
IMAGES = Path(os.environ["IMAGES"])
TOKENIZER = os.environ["TOKENIZER_JSON"]
SHM = Path("/dev/shm")


def candidate():
    source = Path(original.__file__).read_text()
    gate = 'server_args.device == "npu"'
    assert source.count(gate) == 1
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("candidate60711", loader=None))
    exec(compile(source.replace(gate, 'server_args.device in ("npu", "cuda")'), "candidate60711.py", "exec"), mod.__dict__)
    return mod.DeepseekV41ImageProcessor


def setup():
    torch.set_num_threads(2)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER)
    cfg = PretrainedConfig(
        image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_TOKEN),
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )
    reset_context()
    args = ServerArgs(model_path="dummy", device="cuda", image_processor_backend="auto",
                      mm_process_config={}, mm_feature_transport="cpu", mm_preprocess_cache_size_mb=0)
    publish(args, role="tokenizer")
    mode = determine_tensor_transport_mode()
    assert mode != "default"
    processors = [c(cfg, args, tokenizer, mode) for c in (original.DeepseekV41ImageProcessor, candidate())]
    for stage, processor in enumerate(processors):
        assert processor.preprocess_backend == "gpu"
        assert processor._stage_patches == bool(stage)
        assert not processor.mm_preprocess_cache.enabled
        assert not processor.keep_mm_features_on_device
    assert not candidate()(cfg, args, tokenizer, "default")._stage_patches
    return processors


def inputs():
    cat, dog = [(IMAGES / name).read_bytes() for name in ("cat.jpeg", "dog.jpeg")]
    large = io.BytesIO()
    with Image.open(io.BytesIO(cat)) as photo:
        photo.resize((2400, 1700), Image.Resampling.BICUBIC).save(large, "JPEG", quality=90)
    def url(data):
        return "data:image/jpeg;base64," + base64.b64encode(data).decode()
    a, b, c = map(url, (cat, dog, large.getvalue()))
    return {"cat": [a], "dog": [b], "large": [c], "pair": [a, b], "mixed": [a, b, c]}


async def prepare(proc, images):
    out = await proc.process_mm_data_async(images,[proc.image_token_id]*len(images),request_obj=None)
    proc.finalize_cache_identities(out)
    return TokenizedGenerateReqInput(
        input_text="", input_ids=array("q", out.input_ids), input_embeds=None, mm_inputs=out,
        token_type_ids=None, sampling_params=SamplingParams(), return_logprob=False,
        logprob_start_len=0, top_logprobs_num=0, token_ids_logprob=None, stream=False,
    )


async def sample(proc, urls, verify=False):
    images = [ImageData(url=url) for url in urls]
    torch.cuda.synchronize()
    start = clock()
    req = await prepare(proc, images)
    if verify:
        refs = [item.feature for item in req.mm_inputs.mm_items]
    ready = clock()
    wrap_shm_features(req)
    sent = clock()
    if verify:
        names = [SHM/item.feature.shm_name for item in req.mm_inputs.mm_items]
        assert all(p.stat().st_nlink == 1 + int(proc._stage_patches) for p in names)
        del refs
    wire = msgpack_encode(req)
    recv = msgpack_decode(wire)
    unwrap_shm_features(recv)
    unpacked = clock()
    items = recv.mm_inputs.mm_items
    pixels = [torch.as_tensor(item.feature, device="cuda") for item in items]
    gpu = [materialize_image_gpu(x,item.model_specific_data[GPU_PLAN_KEY]) for x,item in zip(pixels,items)]
    torch.cuda.synchronize()
    done = clock()
    if verify:
        assert all(not p.exists() for p in names)
    assert len(items) == len(urls)
    assert all(g.is_cuda and g.dtype==torch.bfloat16 for g in gpu)
    assert all(g.dtype==torch.uint8 and torch.equal(g.cpu(), i.feature) for g,i in zip(pixels,items))
    metadata = [(it.n_vit_h,it.n_vit_w,it.offsets) for it in items]
    elapsed = [(ready-start), (sent-ready), (unpacked-sent), (done-unpacked), (done-start)]
    return [n/1e6 for n in elapsed], gpu, metadata, recv.input_ids

def summarize(rows):
    cols = list(zip(*rows))
    return [statistics.median(c) for c in cols]+[statistics.quantiles(cols[-1],n=100,method='inclusive')[94]]


async def run():
    print("SGLang", original.__file__)
    print("torch",torch.__version__,"runtime",torch.version.cuda,"device",torch.cuda.get_device_name())
    print("GPU resize / CPU transport / empty cache / single request / two CPU threads")
    print(f"{WARMUP} warmup pairs + {PAIRS} alternating pairs. Times in ms.")
    procs = setup()
    before = set(SHM.glob("sgl_shm_*"))
    raw = {}
    for case,urls in inputs().items():
        rows = [[],[]]
        for step in range(WARMUP+PAIRS):
            first = None
            for stage in ([0,1] if step%2==0 else [1,0]):
                times, data, meta, ids = await sample(procs[stage], urls, verify=step==0)
                # Let asyncio release the completed to_thread future outside the timing window.
                await asyncio.sleep(0)
                assert not _sources, (case, step, stage, len(_sources))
                if first is None:
                    first = data,meta,ids
                else:
                    assert first[1] == meta and first[2] == ids
                    assert all(torch.equal(x,y) for x,y in zip(first[0],data,strict=True))
                if step >= WARMUP:
                    rows[stage].append(times)
        print(case,sum(t.nbytes for t in data),"BF16 bytes | prep / wrap / codec+map / H2D+resize / total / P95")
        for label,obs in zip(("PR   ","stage"),rows):
            print(label, " ".join(f"{v:8.3f}" for v in summarize(obs)))
        raw[case]=rows
        Path(os.getenv("SAMPLES","samples.json")).write_text(json.dumps(raw))
        assert not (set(SHM.glob("sgl_shm_*")) - before)
    print("PASS | per-pair CUDA patches, offsets, grids, token IDs, CPU round-trip and cleanup")
    reset_context()


if __name__ == "__main__":
    asyncio.run(run())
