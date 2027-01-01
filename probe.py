import torch,torch_npu,sys,os,inspect
from types import SimpleNamespace as N
from unittest.mock import patch
torch.npu.set_device(0)
from sgl_kernel_npu.operators import moe as ops
from sglang.srt.hardware_backend.npu.moe import mega_gate as n
from sglang.srt.layers.moe import mega_gate as g
from sglang.srt.environ import envs
from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate as old
assert '/tmp/kernel/' in inspect.getfile(ops.bf16_mega_gate)
assert '/tmp/'+sys.argv[1]+'/python/' in n.__file__
print('PASS source',n.__file__,inspect.getfile(ops.bf16_mega_gate))
torch.manual_seed(3816)
dev='npu'
weight=(torch.randn(384,5120)/5120**0.5).bfloat16().npu()
bias=(torch.randn(384)*0.19).npu()
fb=N(forward_mode=N(is_decode=lambda:False,is_extend=lambda:True,is_extend_without_speculative=lambda:True))
d=N(fused_experts=None,pads_expert_ids=True)
moe=N(is_hash=False,layer_id=1,config=N(model_type='deepseek_v41',num_experts_per_tok=6,image_token_id=9),num_fused_shared_experts=0,gate=N(weight=weight,e_score_correction_bias=bias,e_score_correction_bias_vl=None),topk=N(topk_config=N(allow_routed_experts_capture=False,scoring_func='sqrtsoftplus',sqrtsoftplus_log1p=True,renormalize=True,num_shared_topk_slots=0,top_k=6,use_grouped_topk=False,custom_routing_function=None,torch_native=False),enable_waterfill=False,routing_inputs=lambda:(bound,info)),experts=N(is_draft=False,dispatcher=d),routed_scaling_factor=2.5,routed_scaling_factor_fused_in_topk=False)
bound=info=None
f=N(sp_active=False,set=lambda *x:None)
g.get_platform=lambda:N(is_sail=False)
g.get_forward=n.get_forward=lambda:f
n.get_exec=g.get_exec=lambda:N(moe=N(expert_distribution_recorder_mode=None),deterministic=N(enable_deterministic_inference=False))
n.get_parallel=lambda:N(moe_ep_rank=0)
n.get_global_expert_distribution_recorder=lambda:N(on_select_experts=lambda **kw:None)
n.capture_routed_experts_if_allowed=lambda *a:None
envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.set(True)
n.routing_simulation_enabled=lambda:False
moe.mega_gate_supported=n.mega_gate_supported(moe)
assert moe.mega_gate_supported
run=lambda:n.try_mega_gate(moe,x,tokens,fb)
tokens=None
with patch.object(ops,'bf16_mega_gate',wraps=ops.bf16_mega_gate) as call,patch.object(g,'bf16_mega_gate',side_effect=AssertionError('legacy call')):
 for r in (13,256,1,2,128,1024,17,47,257,512,513,768,2048,8192,2049):
    x=(torch.randn(r,5120)*3).bfloat16().npu()
    out=run()
    rw,ri=old(x,weight,6,ep_rank=0,routed_scaling_factor=1.,bias=bias)
    assert torch.equal(out.topk_ids.long(),ri) and torch.equal(out.topk_weights,rw)
    rw,ri,_=ops.moe_gating_top_k(torch.nn.functional.linear(x,weight).float(),6,norm_type=2,bias=bias,out_flag=True)
    assert torch.equal(out.topk_ids,ri) and torch.equal(out.topk_weights,rw),r
    print("CANN",r,"ids",int((out.topk_ids!=ri).sum()),"weights",int((out.topk_weights!=rw).sum()),"max",float((out.topk_weights-rw).abs().max()),flush=True)
 assert call.call_count==15
 print('PASS wrapper only, exact IDs and weights vs prior path and CANN for 15 sizes through 8192')
 x=torch.empty(8193,5120,device=dev,dtype=torch.bfloat16)
 assert run() is None and call.call_count==15
 assert n._within_gate_row_limit(8192,None)
 assert n._within_gate_row_limit(8193,N(capacity=8193))
 assert not n._within_gate_row_limit(8193,N(capacity=8192))
 with patch.dict(os.environ,{'SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK':'8192'}):
    assert not n._within_gate_row_limit(8193,N(capacity=16384))
 print("PASS default and explicit limits, provider capacity and regular fallback at 8193")
 x=torch.randn(128,5120,device=dev,dtype=torch.bfloat16)
 tokens=torch.arange(128,device=dev)
 tid=torch.arange(6,device=dev).expand(128,6).contiguous()
 tid[:,1]=tid[:,0]
 moe.topk.tid2eid=tid
 mapping=torch.arange(383,-1,-1,dtype=torch.int32,device=dev)
 slots=(torch.empty(130,6,dtype=torch.int64,device=dev).fill_(-4),torch.full((130,6),-4.,device=dev))
 provider=N(route_slots=lambda draft,rows:(slots[0][1:-1],slots[1][1:-1]))
 for hashed in (False, True):
    moe.is_hash=hashed
    for live in (97,128,0):
     bound=torch.tensor([live],device=dev,dtype=torch.int32)
     mask=tokens<live
     for fused in (False,True):
      moe.routed_scaling_factor_fused_in_topk=fused
      for direct in (False,True):
       d.fused_experts=provider if direct else None
       info=N(mega_gate_maps=None,ep_dispatch_algorithm='static',partial_logical_to_rank_dispatch_physical_map=mapping) if direct else None
       out=run()
       rw,ri=old(x,weight,6,ep_rank=0,routed_scaling_factor=2.5 if fused else 1.,bias=bias,valid_token_mask=mask,hash_topk_ids=tid.clone() if hashed else None)
       if direct:
        ri[:live]=383-ri[:live]
        for a,b in zip((out.topk_ids,out.topk_weights),slots):
         assert a.data_ptr()==b[1:].data_ptr() and (b[0]==-4).all() and (b[-1]==-4).all()
       assert torch.equal(out.topk_ids.long(),ri) and torch.equal(out.topk_weights,rw)
 print('PASS 24 staging and direct cases including Hash, static EPLB, masking, scale, pointer identity and sentinels')
 moe.is_hash=False
 d.fused_experts=bound=info=None
 moe.gate.e_score_correction_bias_vl=-bias
 v=run()
 if sys.argv[1]=='alone':assert v is None
 else:
    rw,ri=old(x,weight,6,ep_rank=0,routed_scaling_factor=2.5,bias=bias,image_bias=-bias,image_token_mask=tokens==9)
    assert torch.equal(v.topk_ids.long(),ri) and torch.equal(v.topk_weights,rw)
 print('PASS visual boundary',sys.argv[1])
moe.gate.e_score_correction_bias_vl=None
n.routing_simulation_enabled=lambda:True
assert run() is None
n.routing_simulation_enabled=lambda:False
envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.set(False)
assert run() is None
envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.set(True)
moe.is_hash=True
t=tokens
tokens=None
assert run() is None
tokens=t
moe.is_hash=False
print("PASS disabled, simulated routing and missing Hash tokens")
bound=torch.tensor([100],dtype=torch.int32,device=dev)
d.fused_experts=provider
with torch.npu.stream(torch.npu.Stream()):
 for _ in range(3): run()
 torch.npu.synchronize()
 graph=torch.npu.NPUGraph()
 with torch.npu.graph(graph):
    z=run()
 for live in [128,53,0,127]:
    bound.fill_(live)
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.npu.synchronize()
    rw,ri=old(x,weight,6,ep_rank=0,bias=bias,valid_token_mask=tokens<live,routed_scaling_factor=2.5)
    assert torch.equal(z.topk_ids,ri) and torch.equal(z.topk_weights,rw)
    assert z.topk_ids.data_ptr()==slots[0][1:].data_ptr()
 print("PASS NPU graph replay vs eager for 128, 53, 0, 127 live rows with new activations")
torch.npu.synchronize()
d.fused_experts=bound=None
with patch.object(ops,'bf16_mega_gate',side_effect=ValueError('bad input')):
 try:run()
 except ValueError as exc:assert str(exc)=='bad input'
 else:raise AssertionError()
with patch.object(ops,'bf16_mega_gate',side_effect=ImportError('missing lazy backend')) as mock:
 assert run() is None and run() is None and mock.call_count==1
moe.mega_gate_supported=True
del ops.bf16_mega_gate
assert run() is None and not moe.mega_gate_supported
print('PASS missing operator, missing optional backend and propagated input errors')
