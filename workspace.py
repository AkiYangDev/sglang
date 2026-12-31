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
    def build(e,k,num_hash):
        cfg.num_experts=e
        cfg.num_local_experts=local=e//8
        cfg.top_k=k
        provider=dg.DeepGemmMegaMoE(cfg,128)
        def shared(n,k):
            w,s=projection((n,k),True)
            return NS(weight=w.T.contiguous(),weight_scale_inv=s.view(torch.uint8).reshape(n,k//64,2).transpose(0,1).contiguous())
        ffn=NS(gate_up_proj=shared(4608,5120),down_proj=shared(5120,2304))
        moe=NS(_shared_expert_tp1=True,n_shared_experts=1,config=NS(num_hash_layers=num_hash),routed_scaling_factor=1.5,routed_scaling_factor_fused_in_topk=False,shared_experts=ffn)
        provider.configure_layer(moe)
        def routed(n,k):
            w,s=projection((local,n,k),False)
            return w.view(torch.uint8),s.view(torch.uint8)
        layer=NS()
        layer.w13_weight,layer.w13_weight_scale_inv=routed(4608,5120)
        layer.w2_weight,layer.w2_weight_scale_inv=routed(5120,2304)
        # Each expert writes a single, globally unique output column.
        select=torch.nn.functional.one_hot(torch.arange(local)+rank*local,num_classes=5120)
        layer.w2_weight[...,16].copy_((select*0x20).to(torch.uint8).npu())
        provider.pack_routed_weights(layer)
    

        provider.pack_shared_weights()
        return provider

    def data(prov,n,step):
        e,k=prov.geometry["num_experts"],prov.geometry["num_topk"]
        x=torch.zeros(n,5120,dtype=torch.bfloat16)
        x[:,[1,34,3,36]]=torch.tensor([2,1,.5,8],dtype=x.dtype)
        active=(torch.arange(n)+step+rank)%5!=4
        x[~active]=0
        routes=(torch.arange(n)[:,None]*7+torch.arange(k)*59+rank*(e//8)+step*13)%e
        scores=((torch.arange(k)+1)/32).repeat(n,1)
        y=torch.full((n,5120),.75)
        y.scatter_add_(1,routes,scores*(.75*1.5))
        y[~active]=0
        return x.npu(),NS(topk_ids=routes.npu(),topk_weights=scores.npu()),y.bfloat16()

    reuse=os.environ["EXPECT_REUSE"]=="1"
    mm.get_spec=lambda:NS(speculative_algorithm="DSPARK")
    for num_hash in [1,0]:
        t=build(384,6,num_hash)
        d=build(128,3,num_hash)
        device=torch.device('npu',rank)
        target=mm._prepare_deepgemm_workspace(t,device,False)
        draft=mm._prepare_deepgemm_workspace(d,device,True)
        assert target is not draft
        alias=target.buffer.data_ptr()==draft.buffer.data_ptr()
        assert alias==(reuse and num_hash==1)
        size=(target.buffer.nbytes+(0 if alias else draft.buffer.nbytes))//(1024**2)
        assert size==(296 if alias else 546)
        for i in range(48):
            is_draft=i%2==0
            prov,buf=(d,draft) if is_draft else (t,target)
            assert mm._prepare_deepgemm_workspace(prov,device,is_draft) is buf
            n=[128,1,33,127,32,64,1,128][i%8]
            x,state,y=data(prov,n,i)
            if i%4<2:
                ids,weights=prov.route_slots(is_draft,n)
                ids.copy_(state.topk_ids)
                weights.copy_(state.topk_weights)
                state=NS(topk_ids=ids,topk_weights=weights)
            out=prov.run(x,buf,state).cpu()
            torch.testing.assert_close(out,y,atol=0,rtol=0)
        dist.barrier()
        if rank==0:print("PASS EP8 hash",num_hash,"alias",alias,"MiB/rank",size,"48 calls BF16 exact",flush=True)
        mm.destroy_mega_moe_buffers()
        del t,d,prov,target,draft,buf,state,ids,weights
        dist.barrier()
    dist.destroy_process_group()

if __name__=="__main__":main()
