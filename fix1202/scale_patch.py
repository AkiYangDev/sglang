# Diagnostic only. Patch a private copy before starting the worker.
from pathlib import Path as P
root=P('/tmp/python/sglang/srt/hardware_backend/npu/moe')
def edit(name,edits):
    p=root/name
    src=p.read_text()
    for old,new in edits:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    compile(src,str(p),'exec')
    p.write_text(src)
P('/tmp/armab').write_bytes(b'A')
edit('deepgemm.py',[
    ('class DeepGemmMegaMoE:', '''import mmap
with open('/tmp/armab','rb') as _f:
    _scale_control=mmap.mmap(_f.fileno(),0,access=mmap.ACCESS_READ)

class DeepGemmMegaMoE:
    def early(self, rows):
        return rows == 1024 and _scale_control[0] == 66
'''),
    ('        self._shared_expert = moe.shared_experts', '''        assert not moe.routed_scaling_factor_fused_in_topk and moe.routed_scaling_factor!=1
        self._early=partial(self._mega_moe, shared_routed_post_scale=1.0)
        self._shared_expert = moe.shared_experts'''),
    ('        self._mega_moe(\n            output,','''        early = self.early(rows)
        if early:
            assert ids.data_ptr()==buffer.topk_idx.data_ptr() and weights.data_ptr()==buffer.topk_weights.data_ptr()
        fn=self._early if early else self._mega_moe
        fn(
            output,''')])
edit('mega_gate.py',[
    ('    # AscendOps can scale at combine even when the gate writes directly.', '''    early = provider.early(rows)
    if early:
        assert out is not None and not moe.is_hash'''),
    ('scale_in_gate=moe.routed_scaling_factor_fused_in_topk,','scale_in_gate=early or moe.routed_scaling_factor_fused_in_topk,')])
