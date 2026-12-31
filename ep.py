import os, torch, torch_npu, deep_gemm
import torch.distributed as dist
from types import SimpleNamespace as NS
from sglang.srt.hardware_backend.npu.moe import deepgemm as dg, mega_moe as mm
from sglang.srt.layers.moe.token_dispatcher import ascend_ops as ao
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt import runtime_context as ctx
from proj import projection

def main():
    rank=int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    group=dist.group.WORLD
    assert group.size()==8 and deep_gemm.get_num_sms()==28
    assert dg.__file__.startswith('/tmp/suite/python/')
    if rank==0: print("SGLang",dg.__file__,deep_gemm.__version__,flush=True)
    pg=NS(device_group=group,ranks=list(range(8)),world_size=8)
    dg.get_parallel=lambda:NS(tp_group=pg,moe_ep_group=pg,attn_dp_size=8)
    dg.get_exec=lambda:NS(deterministic=NS(enable_deterministic_inference=False),features=NS(enable_memory_saver=False),moe=NS(enable_eplb=False))
    ctx.get_model=lambda:NS(weight_cache_mode='off')
    dg.is_sbo_enabled=dg.is_tbo_enabled=lambda:False
    buffers={}
    mm.get_buffer=dg.get_buffer=lambda name,factory: buffers.setdefault(name,{})
    mm.get_resources=lambda:NS(buffers=buffers)
    ao.get_forward=lambda:NS(npu_moe_valid_topk_ids=False)
    ao.is_dp_attention_enabled=lambda:True
    pg.rank_in_group=rank
    ao.get_parallel=dg.get_parallel
    dg.get_schedule=ao.get_schedule=lambda:NS(chunked_prefill_size=4096,max_running_requests=8192,max_prefill_tokens=16384)
    dg.get_disagg=lambda:NS(disaggregation_mode="null",enable_pd_role_switch=False)
    dg.max_speculative_num_draft_tokens=lambda:5
    ao.max_prefill_buffer_tokens=lambda:4096
    cfg=NS(activation="silu",gemm1_alpha=None,gemm1_clamp_limit=None,swiglu_limit=None,num_experts=384,top_k=6,hidden_size=5120,intermediate_size_per_partition=2304,layer=NS(is_draft=False))
    assert not dg.should_scale_in_topk(6) and dg.should_scale_in_topk(32)
    cfg.num_local_experts=48
    cfg.apply_router_weight_on_input=cfg.no_combine=False
    cfg.num_fused_shared_experts=0
    cfg.is_gated=True
    dispatcher=ao.AscendOpsDispatcher(cfg,AscendOpsConfig(prefill="fused_op",decode="fused_op",fused_op_provider="deepgemm"))
    provider=dispatcher.fused_experts
    assert dispatcher._fused_buffer_capacity==5120
    def shared(n,k):
        w,s=projection((n,k),True)
        return NS(weight=w.T.contiguous(),weight_scale_inv=s.view(torch.uint8).reshape(n,k//64,2).transpose(0,1).contiguous())
    ffn=NS(gate_up_proj=shared(4608,5120),down_proj=shared(5120,2304))
    moe=NS(_shared_expert_tp1=True,n_shared_experts=1,config=NS(num_hash_layers=1),routed_scaling_factor=1.5,routed_scaling_factor_fused_in_topk=False,shared_experts=ffn)
    assert ao.AscendOpsDispatcher.bind_shared_experts(dispatcher,moe)
    def routed(n,k):
        w,s=projection((48,n,k),False)
        return w.view(torch.uint8),s.view(torch.uint8)
    layer=NS()
    layer.w13_weight,layer.w13_weight_scale_inv=routed(4608,5120)
    layer.w2_weight,layer.w2_weight_scale_inv=routed(5120,2304)
    # Each expert writes a single, globally unique output column.
    select=torch.nn.functional.one_hot(torch.arange(48)+rank*48,num_classes=5120)
    layer.w2_weight[...,0].copy_((select*2).to(torch.uint8).npu())
    provider.pack_routed_weights(layer)

    uneven=[4097,4096,1025,1,0,33,257,2048]
    for counts,direct,shift in [([1]*8,False,0),(uneven,False,0),(uneven,True,0),([288]*8,False,0),([1]*8,True,48),([1]*8,True,0)]:
        n=counts[rank]
        active=torch.arange(n)%5!=4
        x=active[:,None].expand(n,5120).to(torch.bfloat16).contiguous().npu()
        routes=(torch.arange(n)[:,None]*7+torch.arange(6)*59+rank*48)%384
        scores=((torch.arange(6)+1)/32).repeat(n,1)
        def oracle(indices):
            y=torch.full((n,5120),0.75)
            y.scatter_add_(1,indices,scores*(0.75*1.5))
            y[~active]=0
            return y.bfloat16()
        sent=(routes+shift)%384
        ids,weights=sent.npu(),scores.npu()
        if direct:
            slots=provider.route_slots(False,n)
            slots[0].copy_(ids)
            slots[1].copy_(weights)
            ids,weights=slots
        ao.get_dp_global_num_tokens=lambda:counts
        state=dispatcher._dispatch_fused_op(x,weights,ids,max(counts)>1).forward_state
        actual=mm.run_mega_moe(x,cfg,state).cpu()
        if shift:
            assert (actual!=oracle(routes)).sum().item()==12
        torch.testing.assert_close(actual,oracle(sent),rtol=0,atol=0)
        dist.barrier()
        if rank==0:
            result="shift +48 detected, 12 changed columns per rank" if shift else "BF16 exact"
            print("PASS EP8",counts,"direct",direct,result,flush=True)
    mm.destroy_mega_moe_buffers()
    dist.destroy_process_group()

if __name__=="__main__":main()
