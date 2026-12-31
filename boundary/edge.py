import time, os, torch, torch_npu, deep_gemm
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
    assert group.size()==8 and deep_gemm.get_num_sms()==32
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
    cap=8192
    dg.get_schedule=ao.get_schedule=lambda:NS(chunked_prefill_size=cap,max_running_requests=128,max_prefill_tokens=cap)
    dg.get_disagg=lambda:NS(disaggregation_mode=None,enable_pd_role_switch=False)
    dg.max_speculative_num_draft_tokens=lambda:1
    ao.max_prefill_buffer_tokens=lambda:cap
    cfg=NS(activation="silu",gemm1_alpha=None,gemm1_clamp_limit=None,swiglu_limit=None,num_experts=384,top_k=6,hidden_size=5120,intermediate_size_per_partition=2304,layer=NS(is_draft=False))
    assert not dg.should_scale_in_topk(6) and dg.should_scale_in_topk(32)
    cfg.num_local_experts=48
    cfg.apply_router_weight_on_input=cfg.no_combine=False
    cfg.num_fused_shared_experts=0
    cfg.is_gated=True
    from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import NPUW4A8MXFP4FusedMoEMethod
    cfg.layer.quant_method=NPUW4A8MXFP4FusedMoEMethod()
    dispatcher=ao.AscendOpsDispatcher(cfg,AscendOpsConfig(prefill="fused_op",decode="fused_op",fused_op_provider="deepgemm"))
    provider=dispatcher.fused_experts
    assert dispatcher._fused_buffer_capacity==cap
    def shared(n,k):
        w,s=projection((n,k),True)
        return NS(weight=w.T.contiguous(),weight_scale_inv=s.view(torch.uint8).reshape(n,k//64,2).transpose(0,1).contiguous())
    ffn=NS(gate_up_proj=shared(4608,5120),down_proj=shared(5120,2304))
    moe=NS(_shared_expert_tp1=True,n_shared_experts=1,config=NS(num_hash_layers=0),routed_scaling_factor=1.5,routed_scaling_factor_fused_in_topk=False,shared_experts=ffn)
    assert ao.AscendOpsDispatcher.configure_shared_experts(dispatcher,moe)
    def routed(n,k):
        w,s=projection((48,n,k),False)
        return w.view(torch.uint8),s.view(torch.uint8)
    layer=cfg.layer
    layer.dispatcher=dispatcher
    layer.w13_weight,layer.w13_weight_scale_inv=routed(4608,5120)
    layer.w2_weight,layer.w2_weight_scale_inv=routed(5120,2304)
    # Each expert writes a single, globally unique output column.
    select=torch.nn.functional.one_hot(torch.arange(48)+rank*48,num_classes=5120)
    layer.w2_weight[...,16].copy_((select*0x20).to(torch.uint8).npu())
    layer.quant_method.process_weights_after_loading(layer)
    from unittest.mock import patch, MagicMock
    from sglang.srt.platforms.npu import NPUSRTPlatform
    from sglang.srt.layers.moe import utils as mu
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
    import sgl_kernel_npu.operators.moe as api
    assert provider._mega_moe is api.deepgemm_mega_moe
    assert provider.num_ai_cores is None and provider.routed_post_scale==1.5
    assert provider.shared_weights is None
    block=MagicMock(spec=DeepseekV2MoE)
    block._combine_includes_shared=True
    block.shared_experts=ffn
    block.experts=NS(dispatcher=dispatcher)
    layer.dispatcher=dispatcher
    model=NS(modules=lambda:iter([block,layer]))
    with patch.object(mu,'get_moe_a2a_backend',return_value=NS(is_ascend_ops=lambda:True)), patch.object(mu,'get_moe_ascend_ops_config',return_value=dispatcher.moe_ascend_ops_config), patch.object(mm,'get_parallel',return_value=dg.get_parallel()):
        NPUSRTPlatform().post_load_model(model)
        assert provider.shared_weights is not None
        mm.prepare_arch35_workspace(model, 'npu')
        assert provider.route_slots(False,1) is not None
    if rank==0: print("PASS post-load pack, EP workspace warmup, #1404 API",api.__file__,flush=True)

    buf=buffers[mm._BUFFER_NAME][provider.buffer_key(False)][1]
    if rank==0:print('WORKSPACE',cap,buf.buffer.nbytes,buf.buffer.nbytes/2**20,'MiB per rank',flush=True)
    assert buf.x.size(0)==cap
    ao.get_dp_global_num_tokens=lambda:[cap+1]+[0]*7
    try:dispatcher._dispatch_fused_op(torch.empty(0,5120),None,None,False)
    except ValueError as e:assert 'capacity of ' in str(e)
    else:raise AssertionError
    assert provider.low_latency is False
    if rank==0: print("PASS general Combine, 8193-row peer rejected", flush=True)
    orig=provider._mega_moe
    seen=[]
    def record(*args,**kwargs):
        seen.append(time.perf_counter())
        return orig(*args,**kwargs)
    provider._mega_moe=record
    def check(counts,direct,phase,offset):
        prefill=phase=="prefill"
        t0=time.perf_counter()
        n=counts[rank]
        active=(torch.arange(n)+offset)%5!=4
        x=torch.zeros(n,5120,dtype=torch.bfloat16)
        x[:,[1,34,3,36]]=torch.tensor([2,1,0.5,8],dtype=x.dtype)
        x[~active]=0
        x=x.npu()
        routes=(torch.arange(n)[:,None]*7+torch.arange(6)*59+rank*48)%384
        scores=((torch.arange(6)+1)/32).repeat(n,1)
        def oracle(indices):
            # E4M3 rounds SiLU(1)*2 to 1.5 and SiLU(1)*4 to 3.
            # Down projections use scales 1/2 and 1/4 respectively.
            y=torch.full((n,5120),0.75)
            y.scatter_add_(1,indices,scores*(0.75*1.5))
            y[~active]=0
            return y.bfloat16()
        sent=(routes+offset)%384
        ids,weights=sent.npu(),scores.npu()
        if direct:
            slots=provider.route_slots(False,n)
            slots[0].copy_(ids)
            slots[1].copy_(weights)
            ids,weights=slots
        ao.get_dp_global_num_tokens=lambda:counts
        state=dispatcher._dispatch_fused_op(x,weights,ids,prefill).forward_state
        before=len(seen)
        actual=mm.run_mega_moe(x,cfg,state).cpu()
        t1=time.perf_counter()
        assert len(seen)==before+1
        assert buffers[mm._BUFFER_NAME][provider.buffer_key(False)][1] is buf
        torch.testing.assert_close(actual,oracle(sent),rtol=0,atol=0)
        dist.barrier()
        if rank==0:print("PASS",phase,counts,"direct" if direct else "copy","BF16 exact",flush=True)
        timings.append((round((seen[-1]-t0)*1000,2),round((t1-seen[-1])*1000,2)))
    timings=[]
    first=[4097,4096,1025,1,0,33,257,2048]
    layouts=[[257]*8,[4096]+first[1:],first,[8192]+first[1:],
             [17,0,4097,8192,4096,4095,1,256]]
    dist.barrier()
    for r in range(2):
        if rank==0:print("START", "cold" if r==0 else "warm", flush=True)
        for i,rows in enumerate(layouts):
            for direct in (False,True):
                check(rows,direct,"prefill",7 if 1<=i<=3 else i*7)
        check([1]*8,False,"decode",95)
        check([16,0,3,1,16,2,8,0],True,"decode",149)
    assert len(seen)==24
    if rank==0:print("PASS 24 calls per rank, cold and warm, one workspace",flush=True)
    for r in range(8):
        dist.barrier()
        if rank==r: print("RANK %d staging and call+readback ms %s"%(rank,timings),flush=True)
    dist.barrier()
    mm.destroy_mega_moe_buffers()
    dist.destroy_process_group()

if __name__=="__main__":main()
