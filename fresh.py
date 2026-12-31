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
    def build(e,k):
        cfg.num_experts=e
        cfg.num_local_experts=local=e//8
        cfg.top_k=k
        provider=dg.DeepGemmMegaMoE(cfg,128)
        def shared(n,k):
            w,s=projection((n,k),True)
            return NS(weight=w.T.contiguous(),weight_scale_inv=s.view(torch.uint8).reshape(n,k//64,2).transpose(0,1).contiguous())
        ffn=NS(gate_up_proj=shared(4608,5120),down_proj=shared(5120,2304))
        moe=NS(_shared_expert_tp1=True,n_shared_experts=1,config=NS(num_hash_layers=0),routed_scaling_factor=1.5,routed_scaling_factor_fused_in_topk=False,shared_experts=ffn)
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
        assert provider.low_latency is None
        return provider
    t=build(384,6)
    d=build(128,3)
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
    # Never switch the Combine policy of a live reference allocation.
    keep_alive=[]
    for tm,dm in [(False,True),(None,None),(False,False)]:
        target=t.ops.SymmBuffer(group,**t.geometry)
        independent=t.ops.SymmBuffer(group,**t.geometry)
        shared=d.ops.SymmBuffer(group,base=target,**d.geometry)
        separate=d.ops.SymmBuffer(group,**d.geometry)
        assert target.buffer.data_ptr()==shared.buffer.data_ptr()!=separate.buffer.data_ptr()
        if rank==0:print("EP8 bytes",target.buffer.nbytes,separate.buffer.nbytes,flush=True)
        keep_alive.extend((shared,separate,independent,target))
        t.low_latency,d.low_latency=tm,dm
        reference=[]
        for alias,buf in [(False,separate),(True,shared)]:
            wrong=diff=0
            first=None
            for i in range(48):
                draft=i%2==0
                prov,b=(d,buf) if draft else (t,target if alias else independent)
                n=[128,1,33,127,32,64,1,128][i%8]
                x,state,y=data(prov,n,i)
                out=prov.run(x,b,state).cpu()
                if first is None and not torch.equal(out,y):
                    row,col=(out!=y).nonzero()[0].tolist()
                    first=(rank,i,draft,row,col,float(out[row,col]),float(y[row,col]))
                wrong+=int((out!=y).sum())
                if alias:diff+=int((out!=reference[i]).sum())
                else:reference.append(out)
            totals=torch.tensor([wrong,diff],dtype=torch.int64,device='npu')
            dist.all_reduce(totals)
            firsts=[None]*8
            dist.all_gather_object(firsts,first)
            if rank==0:
                print("EP8",tm,dm,"alias",alias,"48 calls, errors vs oracle / independent",totals.tolist(),flush=True)
                for err in firsts:
                    if err: print("rank,step,draft,row,col,got,ref",err,flush=True)
    for buf in keep_alive:buf.destroy()
    dist.destroy_process_group()

if __name__=="__main__":main()
