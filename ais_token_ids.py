import os, json, hashlib
from pathlib import Path
from functools import lru_cache
from ais_bench.benchmark.models.api_models.vllm_custom_api import VLLMCustomAPI
from ais_bench.benchmark.registry import MODELS
from cache_usage_observer import retain_cache_usage
from retain_metadata import retain_spec_details

@lru_cache(None)
def corpus():
    raw=Path(__file__).with_name('prompt.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='cc3cfad71f615124718b9b0c1924ff7755f7b2a4cfddfba5fd410279a016f9d9':
        raise RuntimeError("prompt checksum mismatch")
    return json.loads(raw)

def prompt(i,phase):
    if phase=='small': return corpus()[0:1024]
    a=corpus()
    start=15137*i+371
    n=[118784,118784,118784,118784,114688][i%5]
    prefix=a[start:start+n]
    prefix[0]=201+i  # independent keys for every sample, common to prime and formal
    suffix0=420000+101*i if phase=='prime' else 635000+131*i
    suffix=a[suffix0:suffix0+131072-n]
    suffix[0]=101 if phase=='prime' else int(os.getenv('FORMAL_TAG','103'))
    ids=prefix+suffix
    assert len(ids)==131072
    return ids

@MODELS.register_module()
class SGLangTokenIDCompletion(VLLMCustomAPI):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ids=[prompt(i,os.environ['PHASE']) for i in range(int(os.environ['NUM']))]
    async def get_request_body(self,input_data,max_out_len,output,**kwargs):
        i=int(str(input_data).strip())
        data=await super().get_request_body(self.ids[i],max_out_len,output,**kwargs)
        output.input=str(i)
        return data
    async def parse_stream_response(self,api_response,output):
        await super().parse_stream_response(api_response,output)
        retain_cache_usage(api_response,output)
        retain_spec_details(api_response,output)
        e=api_response.get('sglext') or {}
        if isinstance(e,dict) and isinstance(e.get('cached_tokens_details'),dict):
            output.extra_details_data['tiers']=dict(e['cached_tokens_details'])
