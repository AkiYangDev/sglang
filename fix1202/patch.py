from pathlib import Path as P
root=P('/tmp/python/sglang/srt/hardware_backend/npu/moe')
p=root/'mega_moe.py'
a=p.read_text()
i=a.index('            _prepare_deepgemm_workspace(')
j=a.index('        elif',i)
a=a[:i]+'''            import copy
            dp = dispatcher.fused_experts
            assert dp.capacity == 1024 and dp.low_latency is None
            auto = _prepare_deepgemm_workspace(dp, torch.device(device), is_draft=False)
            ht = copy.copy(dp)
            ht.low_latency = False
            general = _prepare_deepgemm_workspace(ht, torch.device(device), is_draft=False)
            assert general is not auto
            dispatcher.ab_ht = ht
            if not hasattr(prepare_ab, "switch"):
                import mmap
                with open("/tmp/armab","rb") as f:
                    prepare_ab.switch = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
                print("AB_READY",auto.num_bytes,general.num_bytes,flush=True)
            dispatcher.armab=prepare_ab.switch
'''+a[j:]
p.write_text(a+'\ndef prepare_ab(): pass\n')
P('/tmp/armab').write_bytes(b'A')
p=root/'mega_gate.py'
a=p.read_text().replace('provider = moe.experts.dispatcher.fused_experts','provider = moe.experts.dispatcher.choose_ab()')
p.write_text(a)
p=root.parents[2]/'layers/moe/token_dispatcher/ascend_ops.py'
a=p.read_text()
i=a.index('    def _dispatch_fused_op(')
a=a[:i]+'''    def choose_ab(self):
        if self._dispatch_mode()[0] and self.armab[0] == 66:
            return self.ab_ht
        return self.fused_experts

'''+a[i:]
assert 'deepgemm=self.fused_experts,' in a
p.write_text(a.replace('deepgemm=self.fused_experts,','deepgemm=self.choose_ab(),'))
print("AB instrumentation installed")

