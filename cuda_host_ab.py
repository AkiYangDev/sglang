"""Local CPU dispatch experiment only. No changes to the checked-out source."""

import asyncio
import base64
import io
import os
from statistics import median, quantiles
from time import perf_counter_ns
from types import SimpleNamespace

import msgspec
import torch
from PIL import Image
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from sglang.srt.managers.mm_utils import wrap_shm_features
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook

WARMUPS = 6
PAIRS = 60


async def one(processor, stage, url):
    # Alternate only the already resolved staging decision on the same instance.
    processor._stage_patches = stage
    image = ImageData(url=url)
    t0 = perf_counter_ns()
    out = await processor.process_mm_data_async(
        [image], [processor.image_token_id], request_obj=None
    )
    processor.finalize_cache_identities(out)
    src = out.mm_items[0].feature
    request = SimpleNamespace(mm_inputs=out)
    t1 = perf_counter_ns()
    wrap_shm_features(request)
    t2 = perf_counter_ns()
    pointer = out.mm_items[0].feature
    try:
        assert os.stat("/dev/shm/" + pointer.shm_name).st_nlink == 1 + int(stage)
        wire = msgspec.msgpack.encode(pointer, enc_hook=enc_hook)
        received = msgspec.msgpack.decode(wire, ext_hook=ext_hook).materialize()
        assert torch.equal(src, received)
        return received, ((t1-t0)/1e6, (t2-t1)/1e6, (t2-t0)/1e6)
    finally:
        pointer.close_and_unlink()


async def run():
    torch.set_num_threads(2)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.environ["TOKENIZER_JSON"])
    config = PretrainedConfig(
        image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_TOKEN),
        vision_patch_size=14, vision_downsample_ratio=3, vision_max_n_token=1024,
        vision_min_pixels=295936, vision_max_wh_ratio=None,
    )
    reset_context()
    args = ServerArgs(model_path="dummy", device="cuda", image_processor_backend="pil",
                      mm_process_config={}, mm_feature_transport="cpu", mm_preprocess_cache_size_mb=0)
    publish(args, role="tokenizer")
    processor = DeepseekV41ImageProcessor(config, args, tokenizer, determine_tensor_transport_mode())
    assert not processor._stage_patches and not processor.keep_mm_features_on_device
    assert not processor.mm_preprocess_cache.enabled and processor.transport_mode != "default"
    print("CPU-only probe | device=cuda config | feature transport=cpu | single node | PIL")
    print("No GPU execution. Current PR vs experimental staging. Times in ms.")
    print("One JPEG per request, no preprocessing cache, 6 warmups + 60 paired observations")
    for width,height in ((574,424), (2400,1700)):
        buffer = io.BytesIO()
        image = Image.linear_gradient("L").resize((width,height)).convert("RGB")
        image.save(buffer, format="JPEG", quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        samples = {False: [], True: []}
        for i in range(PAIRS+WARMUPS):
            a = None
            for stage in ((False, True) if i%2==0 else (True, False)):
                result, timing = await one(processor, stage, url)
                if a is not None:
                    assert torch.equal(a, result)
                a = result
                if i >= WARMUPS:
                    samples[stage].append(timing)
        print(f"JPEG {width}x{height} -> {result.nbytes} bytes, exact matches in all pairs")
        for stage,values in samples.items():
            prep, dispatch, total = zip(*values)
            print(f"stage={str(stage):5} prep P50={median(prep):.3f} dispatch P50={median(dispatch):.3f}"
                  f" total P50={median(total):.3f} P95={quantiles(total,n=100,method='inclusive')[94]:.3f}")
    processor._stage_patches = False
    reset_context()


def test_ab():
    asyncio.run(run())
