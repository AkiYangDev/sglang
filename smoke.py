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
