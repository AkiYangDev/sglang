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
    assert dg.__file__.startswith('/tmp/python/')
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
    cap=1024
    cfg=NS(activation="silu",gemm1_alpha=None,gemm1_clamp_limit=None,swiglu_limit=None,num_experts=384,top_k=6,hidden_size=5120,intermediate_size_per_partition=2304,layer=NS(is_draft=False))
    assert not dg.should_scale_in_topk(6) and dg.should_scale_in_topk(32)
    provider=dg.DeepGemmMegaMoE(cfg,cap)
    dispatcher=NS(ep_group=group,ep_size=8,ep_rank=rank,num_local_experts=48,fused_experts=provider,_fused_buffer_capacity=cap)
    def shared(n,k):
        w,s=projection((n,k),True)
        return NS(weight=w.T.contiguous(),weight_scale_inv=s.view(torch.uint8).reshape(n,k//64,2).transpose(0,1).contiguous())
    ffn=NS(gate_up_proj=shared(4608,5120),down_proj=shared(5120,2304))
    moe=NS(_shared_expert_tp1=True,n_shared_experts=1,config=NS(num_hash_layers=0),routed_scaling_factor=1.5,routed_scaling_factor_fused_in_topk=False,shared_experts=ffn)
    assert ao.AscendOpsDispatcher.bind_shared_experts(dispatcher,moe)
    def routed(n,k):
        w,s=projection((48,n,k),False)
        return w.view(torch.uint8),s.view(torch.uint8)
    layer=NS()
    layer.w13_weight,layer.w13_weight_scale_inv=routed(4608,5120)
    layer.w2_weight,layer.w2_weight_scale_inv=routed(5120,2304)
    provider.pack_routed_weights(layer)
    import copy
    mm._prepare_deepgemm_workspace(provider,torch.device('npu'),False)
    ht=copy.copy(provider)
    ht.low_latency=False
    mm._prepare_deepgemm_workspace(ht,torch.device('npu'),False)
    assert provider.low_latency is None and provider.routed is ht.routed
    assert provider.route_slots(False,1)[0].data_ptr() != ht.route_slots(False,1)[0].data_ptr()
    standard=provider
    for reverse in [False,True]:
        for label,provider in [('auto',standard),('ht',ht)]:
            dispatcher.fused_experts=provider
            for counts,direct in [([1024]*8,True),([4]*8,True),([1024,961,513,1,0,33,257,512],False),([2]*8,False),([1024]*8,False)]:
                n=counts[rank]
                x=torch.ones(n,5120,dtype=torch.bfloat16,device='npu')
                ids=((torch.arange(n)[:,None]*7+torch.arange(6)+rank*48)%384).npu()
                weights=((torch.arange(6)+1)/32).repeat(n,1).npu()
                if reverse:
                    weights = weights * 0.5
                if direct:
                    slots=provider.route_slots(False,n)
                    slots[0].copy_(ids)
                    slots[1].copy_(weights)
                    ids,weights=slots
                ao.get_dp_global_num_tokens=lambda:counts
                state=ao.AscendOpsDispatcher._dispatch_fused_op(dispatcher,x,weights,ids,max(counts)>1).forward_state
                actual=mm.run_mega_moe(x,cfg,state)
                expected=torch.full((n,5120),0.75+0.75*(21/32)*1.5*(0.5 if reverse else 1.0),dtype=torch.bfloat16)
                torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
                dist.barrier()
                if rank==0:print('PASS EP8',label,counts,'direct',direct,'BF16 exact',flush=True)
    from functools import partial
    import statistics
    # Same BF16 input, physical route IDs and projection weights. The third
    # arm moves the factor into the slot weights as in the historical port.
    early=copy.copy(ht)
    early._mega_moe=partial(ht._mega_moe,shared_routed_post_scale=1.0)
    n=1024
    x=torch.ones(n,5120,dtype=torch.bfloat16,device='npu')
    ids=((torch.arange(n)[:,None]*7+torch.arange(6)+rank*48)%384).npu()
    weights=((torch.arange(6)+1)/32).repeat(n,1).npu()
    early_w=weights*1.5
    expected=torch.full((n,5120),0.75+0.75*(21/32)*1.5,dtype=torch.bfloat16)
    ao.get_dp_global_num_tokens=lambda:[n]*8
    modes=[standard,ht,early]
    elapsed=[]
    for rep in range(13):
        times=[0.0]*3
        order=[0,1,2] if rep%2 else [2,1,0]
        for j in order:
            provider=modes[j]
            dispatcher.fused_experts=provider
            idx,w=provider.route_slots(False,n)
            idx.copy_(ids)
            w.copy_(early_w if j==2 else weights)
            state=ao.AscendOpsDispatcher._dispatch_fused_op(dispatcher,x,w,idx,True).forward_state
            events=[torch.npu.Event(enable_timing=True) for _ in range(2)]
            actual=mm.run_mega_moe(x,cfg,state)
            torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
            dist.barrier()
            for _ in range(3):actual=mm.run_mega_moe(x,cfg,state)
            events[0].record()
            for _ in range(20):actual=mm.run_mega_moe(x,cfg,state)
            events[1].record()
            events[1].synchronize()
            times[j]=events[0].elapsed_time(events[1])/20
            torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
        if rep>0:elapsed.append(times)
    if rank==0:
        print("MEASURED ms per call rank0, LL28 post / HT28 post / HT28 early",elapsed,flush=True)
        print("MEDIAN",*[statistics.median(col) for col in zip(*elapsed)],flush=True)
        print("CHANGE HT vs LL, early vs post (%)",*[100*statistics.median(t[j]/t[j-1]-1 for t in elapsed) for j in [1,2]],flush=True)

    mm.destroy_mega_moe_buffers()
    dist.destroy_process_group()

if __name__=="__main__":main()

