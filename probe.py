import sys,torch,torch_npu
from types import SimpleNamespace as NS
from sglang.srt.hardware_backend.npu.moe import deepgemm as dg
from sglang.srt.layers.moe.token_dispatcher import ascend_ops as ao
from sglang.srt.layers.moe.utils import AscendOpsConfig as C
from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import NPUW4A8MXFP4FusedMoEMethod
from sglang.srt.hardware_backend.npu.quantization.online_moe_methods import NPUW4A8MXFP4OnlineMoEMethod
from sglang.srt import runtime_context as ctx
torch.npu.set_device(0)
pg=NS(device_group=object(),ranks=list(range(8)),world_size=8,rank_in_group=0)
dg.get_parallel=ao.get_parallel=lambda:NS(tp_group=pg,moe_ep_group=pg,attn_dp_size=8)
dg.get_exec=lambda:NS(deterministic=NS(enable_deterministic_inference=False),features=NS(enable_memory_saver=False),moe=NS(enable_eplb=False))
ctx.get_model=lambda:NS(weight_cache_mode='off')
dg.is_sbo_enabled=dg.is_tbo_enabled=lambda:False
dg.get_schedule=ao.get_schedule=lambda:NS(chunked_prefill_size=4096,max_running_requests=256,max_prefill_tokens=16384)
dg.get_disagg=lambda:NS(disaggregation_mode='decode',enable_pd_role_switch=False)
dg.max_speculative_num_draft_tokens=lambda:1
ao.max_prefill_buffer_tokens=lambda:4096
cfg=NS(activation="silu",gemm1_alpha=None,gemm1_clamp_limit=None,swiglu_limit=None,num_experts=384,top_k=6,hidden_size=5120,intermediate_size_per_partition=2304,layer=NS(is_draft=False),num_local_experts=48,apply_router_weight_on_input=False,no_combine=False,num_fused_shared_experts=0,is_gated=True)
online=NPUW4A8MXFP4OnlineMoEMethod()
checkpoint=NPUW4A8MXFP4FusedMoEMethod()
assert type(online._make_kernel('w2')) is type(checkpoint.w2_kernel)
for provider in ('cann','deepgemm'):
 for quant in (online,checkpoint):
  cfg.layer.quant_method=quant
  opts=C(prefill='fused_op',decode='fused_op',fused_op_provider=provider)
  incompatible=provider=='deepgemm' and quant is online
  try:
   dispatch=ao.AscendOpsDispatcher(cfg,opts)
  except ValueError as e:
   assert incompatible and sys.argv[1]=='new' and 'NPUW4A8MXFP4OnlineMoEMethod' in str(e),str(e)
   print('PASS rejected at dispatcher creation:',e)
   continue
  if incompatible:
   assert sys.argv[1]=='old'
   moe=NS(_shared_expert_tp1=True,n_shared_experts=1,config=NS(num_hash_layers=1),routed_scaling_factor=1.5,routed_scaling_factor_fused_in_topk=False)
   assert dispatch.configure_shared_experts(moe)
   try: dispatch.fused_experts.pack_shared_weights(None)
   except RuntimeError as e: print('PASS old accepted incompatible loader; missing pack only detected at post-load:',e)
   else: raise AssertionError
  else: print('PASS accepted',provider,type(quant).__name__)
