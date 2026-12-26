import pathlib
base=pathlib.Path('python/sglang/srt')
f=base/'speculative/dspark_components/dspark_worker_v2.py'
s=f.read_text()
def swap(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
swap('    def forward_batch_generation(','''    def forward_batch_generation(self, batch, *args, **kwargs):
        import time, os, json
        if not hasattr(self, "_q46"):
            self._q46=[]
            self._i46=0
            self._file46=open("events-%d.jsonl"%torch.distributed.get_rank(),"a",buffering=1)
        while self._q46 and self._q46[0][1][-1][1].query():
            row, events=self._q46.pop(0)
            row["ms"]={k:round(events[0][1].elapsed_time(v),4) for k,v in events[1:]}
            print(json.dumps(row),file=self._file46)
        self._i46+=1
        pre=batch.num_prefill_rows if batch.forward_mode.is_mixed() else (len(batch.reqs) if batch.forward_mode.is_extend() else 0)
        pre=pre or 0
        r=dict(i=self._i46,host=time.time(),p=list((batch.extend_lens or [])[:pre]),d=len(batch.reqs)-pre)
        self._ev46=[]
        self._prof46=None
        self._graph46=None
        self._mark46("start")
        out=self._real46(batch,*args,**kwargs)
        self._mark46("end")
        if self._prof46 is not None:
            self._prof46.stop()
            self._profiled46=True
        r["graph"]=self._graph46 if self._graph46 is not None else bool(getattr(out,"can_run_cuda_graph",False))
        self._q46.append((r,self._ev46))
        return out

    def _mark46(self,k):
        e=torch.npu.Event(enable_timing=True)
        e.record()
        self._ev46.append((k,e))

    def _real46(''')
swap('        pre_result = self._forward_prefill(pre, None)', '''        import os
        if not getattr(self,"_profiled46",False) and os.path.exists("profile46"):
            from torch_npu import profiler as prof
            self._prof46=prof.profile(
                activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
                record_shapes=False,with_stack=False,profile_memory=False,
                on_trace_ready=prof.tensorboard_trace_handler(
                    os.path.abspath("raw46"),worker_name="rank%d"%torch.distributed.get_rank(),analyse_flag=False),
                experimental_config=prof._ExperimentalConfig(
                    export_type=prof.ExportType.Text,profiler_level=prof.ProfilerLevel.Level1))
            self._prof46.start()
        pre_result = self._forward_prefill(pre, None)''')
for old,label,after in [
 ('pre_result = self._forward_prefill(pre, None)','p',True),
 ('dec_result = self._forward_decode(dec, None, grammar_barrier)','d',True),
 ('with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):','draft0',False),
 ('draft_block_ids = proposal.draft_block_ids','draft1',False),
 ('with self._observers.segment(InfoSegment.TARGET_VERIFY):','verify0',False),
 ('logits_output = target_verify.logits_output','verify1',False)]:
 a='        '+old+'\n'
 if label=='draft1': a='        if self._verify_inputs_ready is not None:\n            self._stage_target_verify_metadata(\n'
 mark='        self._mark46("'+label+'")\n'
 if label=='d': mark+='        self._graph46=bool(dec_result.can_run_cuda_graph)\n'
 pos=s.index(a,s.index('    def _forward_decode(') if label not in ('p','d') else 0)
 s=s[:pos]+(a+mark if after else mark+a)+s[pos+len(a):]
f.write_text(s)
f=base/'managers/schedule_policy.py'
s=f.read_text()
swap('            self.rem_chunk_tokens -= num_mixed_decode_tokens','''            if not __import__("os").path.exists("restore512"):
                self.rem_chunk_tokens -= num_mixed_decode_tokens''')
f.write_text(s)
