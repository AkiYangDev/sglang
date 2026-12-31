from types import SimpleNamespace
from unittest.mock import patch
import torch,torch_npu
torch.npu.set_device(0)
from sglang.srt.hardware_backend.npu.moe import topk
import pre_topk
torch.npu.set_device(0)
print('Device',torch.npu.get_device_name(0),torch.__version__,torch_npu.__version__)
def gate(module,x,cfg):
    # Inspect the actual NPU operator results before recording or remapping.
    with patch.object(module,'_finalize_topk_npu',side_effect=lambda **kw: (kw['topk_weights'],kw['topk_ids'])):
        weights,ids=module.fused_topk_npu(None,x,cfg)
    return weights.cpu(),ids.cpu().long()
for rows in (1,128):
    x=torch.linspace(-4,4,64).repeat(rows,1)
    logits=x.npu()
    for renorm in (False,True):
        ref,ids=torch.softmax(x,dim=-1).topk(32,dim=1)
        if renorm:ref=ref/ref.sum(-1,keepdim=True)
        for enabled,factor in [(True,3.),(False,3.),(True,1.)]:
            cfg=SimpleNamespace(use_grouped_topk=False,correction_bias=None,scoring_func='softmax',renormalize=renorm,
                num_shared_topk_slots=0,top_k=32,topk_group=None,num_expert_group=None,
                routed_scaling_factor=factor,apply_routed_scaling_factor_on_output=enabled)
            old,oids=gate(pre_topk,logits,cfg)
            new,nids=gate(topk,logits,cfg)
            expected=ref*(factor if enabled else 1.)
            print(f'rows={rows} renorm={renorm} enabled={enabled} scale={factor:g} old_err={(old-expected).abs().max().item():.7g} new_err={(new-expected).abs().max().item():.7g}')
            assert torch.equal(nids,ids) and torch.equal(oids,ids)
            torch.testing.assert_close(new,expected,atol=1e-5,rtol=1e-5)
            if enabled and factor!=1:assert not torch.allclose(old,expected)
            else:assert torch.equal(old,new)
print('PASS 12 cases, 4 reproduced mismatches and 8 unchanged controls')

