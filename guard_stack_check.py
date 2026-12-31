import contextlib, itertools, torch, hashlib, json, importlib.util
from types import SimpleNamespace as NS
from unittest.mock import patch
from sglang.srt.models import deepseek_v2 as model
from sglang.srt.arg_groups import moe_hook
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt.hardware_backend.npu.moe.deepgemm import DeepGemmMegaMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput

with patch.object(moe_hook, 'get_platform',return_value=NS(is_npu=False)):
    for main,draft in [('ascend_ops',None),('none','ascend_ops')]:
        try: moe_hook.validate_ascend_ops_config(NS(moe_a2a_backend=main,speculative_moe_a2a_backend=draft,moe_ascend_ops_config=None))
        except ValueError as exc:assert 'only supported on NPU' in str(exc)
        else:raise AssertionError
print('PASS non-NPU config rejects AscendOps for main and draft')
class Top:
    def __call__(self,*args):events.append("topk")
    def empty_topk_output(self,device):
        events.append("empty")
        return StandardTopKOutput(torch.empty(0,6),torch.empty(0,6,dtype=torch.int32),torch.empty(0,6))
class Alt:
    def wait_stream(self,s):events.append('wait_stream')
    def record_event(self):events.append('record_event');return object()
    def wait_event(self,e):events.append('wait_event')
cases=[]
for hit,route,rows,stream,scaled in itertools.product((True,False),('separate','combine','slot'),(0,3),('default','alt','breakable'),(False,True)):
    events=[]
    def gate(*args):
        events.append("try")
        return (1,2,3) if hit else None
    model.npu_mega_gate=NS(try_mega_gate=gate)
    def shared(x):
        events.append('shared')
        return torch.full_like(x,7)
    def run(hidden_states,topk_output):
        events.append('run')
        return torch.full_like(hidden_states,14.5 if route=='combine' else (7.5 if scaled else 3.))
    m=NS(is_hash=False,moe_a2a_backend=NS(is_ascend_ops=lambda:True),_combine_includes_shared=route=='combine',_fuse_shared_experts_inside_sbo=False,num_fused_shared_experts=int(route=='slot'),
        _forward_shared_experts=shared,alt_stream=Alt() if stream!='default' else None,gate=lambda *a,**k:events.append('gate'),topk=Top(),experts=run,
        routed_scaling_factor=2.5,routed_scaling_factor_fused_in_topk=scaled)
    with (patch.object(model,'is_in_breakable_cuda_graph',return_value=stream=='breakable'),
          patch.object(torch.cuda,'current_stream',return_value=Alt()),
          patch.object(torch.cuda,'stream',side_effect=lambda s:contextlib.nullcontext()),
          patch.object(torch.Tensor,'record_stream',lambda t,s:events.append('record_stream'))):
        out=model.DeepseekV2MoE.forward_deepep(m,torch.zeros(rows,1),None)
    expected=(['try'] if hit else ['try','gate']) if rows else ['empty']
    if route=='separate' and rows:
        if stream=='default':expected+=['shared']
        else:
            expected+=['wait_stream','shared','record_stream','record_event']
            if stream=='breakable':expected+=['wait_event']
    expected+=(['topk'] if rows and not hit else [])+['run']
    if rows and route=='separate' and stream=='alt':expected+=['wait_event']
    assert events==expected,(route,rows,stream,scaled,events)
    assert out.shape==(rows,1) and out.eq(7.5 if route=='slot' else 14.5).all()
    cases.append((events,out.tolist()))
print('PASS forward_deepep, 72 CPU checks including simulated MegaGate hit/fallback, simulated streams, expert calls and empty ranks', hashlib.sha256(json.dumps(cases).encode()).hexdigest()[:16])

