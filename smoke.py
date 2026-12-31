import importlib.util, sys, json, torch
from types import SimpleNamespace as NS
assert importlib.util.find_spec('deep_gemm') is None
from sglang.srt.layers.moe.token_dispatcher import ascend_ops as a
from sglang.srt.layers.moe.utils import AscendOpsConfig as C
from sglang.srt.hardware_backend.npu import utils
assert C.from_json_str(None).fused_op_provider=='cann'
cfg=NS(num_experts=384,num_local_experts=48,top_k=6,hidden_size=5120,apply_router_weight_on_input=False,no_combine=False,num_fused_shared_experts=0,is_gated=True)
p=NS(device_group=object(),rank_in_group=0,world_size=8)
a.get_parallel=lambda:NS(tp_group=p,moe_ep_group=p)
a.is_in_prefill_graph_scope=lambda:False
a.is_dp_attention_enabled=lambda:True
a.max_prefill_buffer_tokens=lambda:8192
a.get_forward=lambda:NS(npu_moe_valid_topk_ids=False)
utils.is_npu_arch35=lambda:True
opts={'prefill':'fused_op','decode':'fused_op'}
for provider in ({},{'fused_op_provider':'cann'}):
    c=C.from_json_str(json.dumps(opts|provider))
    d=a.AscendOpsDispatcher(cfg,c)
    assert not d.bind_shared_experts(None)
    for prefill in (True,False):
        a.get_is_extend_in_batch=lambda:prefill
        n=3 if prefill else 1
        a.get_dp_global_num_tokens=lambda:[n]*8
        x=torch.ones(n,5120,dtype=torch.bfloat16)
        out=d.dispatch(x,(torch.ones(n,6),torch.zeros(n,6,dtype=torch.int64),None))
        state=out.forward_state
        assert out.exec_mode=='fused_op' and state.deepgemm is None and state.ep_size==8
        assert d.combine(a.AscendOpsCombineInput(x,state)) is x
    print('PASS CANN dispatch prefill and decode:',provider or 'provider omitted')
assert 'deep_gemm' not in sys.modules and 'sglang.srt.hardware_backend.npu.moe.deepgemm' not in sys.modules
print('PASS deep_gemm absent and adapter unloaded')
for change in ({'fused_op_provider':'typo'},{'prefill':'allgather'},{'decode':'low_latency'},{'fused_op_provide':'cann'}):
    try:C.from_json_str(json.dumps(opts|{'fused_op_provider':'deepgemm'}|change))
    except ValueError:continue
    raise AssertionError(change)
print('PASS rejected 4 invalid configs')

from sglang.srt.hardware_backend.npu.moe import deepgemm as dg
dg.DeepGemmMegaMoE=lambda config,capacity:NS(capacity=capacity)
dg.get_parallel=lambda:NS(attn_dp_size=8)
c=C.from_json_str(json.dumps(opts|{'fused_op_provider':'deepgemm'}))
def size(role,chunk=512,switch=False,limit=1024,window=5):
    a.max_prefill_buffer_tokens=lambda:max(chunk,0)
    dg.get_schedule=a.get_schedule=lambda:NS(chunked_prefill_size=chunk,max_prefill_tokens=16384,max_running_requests=limit)
    dg.max_speculative_num_draft_tokens=lambda:window
    dg.get_disagg=lambda:NS(disaggregation_mode=role,enable_pd_role_switch=switch)
    return a.AscendOpsDispatcher(cfg,c)
d=size('null')
assert d.fused_experts.capacity==640
assert size('prefill').fused_experts.capacity==512
assert size('decode',-1).fused_experts.capacity==640
assert size('decode',8192,True).fused_experts.capacity==8192
assert size('prefill',512,True).fused_experts.capacity==640
assert size('null',limit=None).fused_experts.capacity==20480
assert size('null',window=None).fused_experts.capacity==512
print('PASS Verify capacity: mixed 640, P 512, D 640, role switch, auto requests and plain decode')
for role,switch in [('null',False),('prefill',False),('decode',True)]:
    try:size(role,-1,switch)
    except ValueError as ex:
        assert 'chunked-prefill-size' in str(ex)
        continue
    raise AssertionError(role)
print('PASS disabled chunk rejected for mixed, prefill and switchable decode, allowed for fixed decode')
for local,peer in [(640,0),(0,640),(0,641),(641,0)]:
    a.get_dp_global_num_tokens=lambda:[peer]+[0]*7
    try:d._dispatch_fused_op(torch.empty(local,1),None,None,False)
    except ValueError as ex:
        assert max(local,peer)==641 and 'capacity of 640' in str(ex)
    else:assert max(local,peer)==640
print('PASS local and peer boundary: accepted 640, rejected 641')
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
class Top:
    def __call__(self,*args):return None
    def empty_topk_output(self,*args):return None
m=NS(_combine_includes_shared=True,_fuse_shared_experts_inside_sbo=False,num_fused_shared_experts=0,
     alt_stream=None,gate=lambda *args,**kwargs:None,topk=Top(),experts=lambda hidden_states,topk_output:hidden_states)
for n in (0,2):
    x=torch.full((n,1),3.)
    assert DeepseekV2MoE.forward_deepep(m,x,None) is x
m._combine_includes_shared=False
m._forward_shared_experts=lambda x:torch.full_like(x,7)
m.routed_scaling_factor=2.5
m.routed_scaling_factor_fused_in_topk=False
assert DeepseekV2MoE.forward_deepep(m,x,None).eq(14.5).all()
print('PASS model combine: empty and active ranks, unfused control 3 * 2.5 + 7')

