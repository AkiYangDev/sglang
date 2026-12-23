"""Exercise DeepSeek-V4.1 processor selection and local SHM on CPU only."""

import asyncio
import os
from types import SimpleNamespace

import msgspec
import torch
from PIL import Image
from transformers import PreTrainedTokenizerFast

from sglang.srt.managers.mm_utils import wrap_shm_features
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook


def test_routes():
    print("CPU only | DeepSeek-V4.1 | PIL | single node | local CPU feature transport")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.environ["TOKENIZER_JSON"])
    config = SimpleNamespace(
        image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_TOKEN),
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )
    for device, expected_links in (("cuda", 1), ("npu", 2)):
        reset_context()
        args = ServerArgs(model_path="dummy", device=device,
                          image_processor_backend="pil", mm_process_config={},
                          mm_feature_transport="cpu", mm_preprocess_cache_size_mb=0)
        publish(args, role="tokenizer")
        processor = DeepseekV41ImageProcessor(
            config, args, tokenizer, determine_tensor_transport_mode()
        )
        output = asyncio.run(processor.process_mm_data_async(
            [Image.new("RGB", (1024, 768), (5, 33, 182))],
            [config.image_token_id], request_obj=None
        ))
        patches = output.mm_items[0].feature
        assert patches.is_cpu
        wrap_shm_features(SimpleNamespace(mm_inputs=output))
        pointer = output.mm_items[0].feature
        try:
            links = os.stat("/dev/shm/" + pointer.shm_name).st_nlink
            assert links == expected_links
            encoded = msgspec.msgpack.encode(pointer, enc_hook=enc_hook)
            received = msgspec.msgpack.decode(encoded, ext_hook=ext_hook).materialize()
            assert torch.equal(received, patches)
            print(f"device={args.device}  dtype={patches.dtype}  bytes={patches.nbytes}"
                  f"  links={links}  exact={torch.equal(received, patches)}")
        finally:
            pointer.close_and_unlink()
            reset_context()
