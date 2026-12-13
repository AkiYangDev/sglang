from functools import lru_cache

from ais_bench.benchmark.models.api_models.vllm_custom_api import VLLMCustomAPI
from ais_bench.benchmark.registry import MODELS


from cache_usage_observer import retain_cache_usage
from retain_metadata import retain_spec_details

@lru_cache(maxsize=1)
def get_prompts():
    import json,hashlib
    from pathlib import Path
    raw=Path(__file__).with_name("prompt.ids.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="c1064f39716624d1dba3bf35313dab80f00562efb8ba521c87f16e2251261c71"
    prompt=json.loads(raw)
    assert len(prompt)==131072 and all(type(x)==int for x in prompt)
    return [prompt]*3072

@MODELS.register_module()
class SGLangTokenIDCompletion(VLLMCustomAPI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = get_prompts()

    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        sample = int(str(input_data).strip())
        if not 0 <= sample < len(self.prompts):
            raise ValueError(f"Unknown benchmark sample {sample}")
        request = await super().get_request_body(self.prompts[sample], max_out_len, output, **kwargs)
        output.input = str(sample)
        return request

    async def parse_stream_response(self, api_response, output):
        await super().parse_stream_response(api_response, output)
        retain_cache_usage(api_response, output)
        retain_spec_details(api_response, output)
