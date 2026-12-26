"""Run against a checkout of sgl-project/sglang@959cfe42c4. No model or device."""
import ast,subprocess,sys
from types import SimpleNamespace as NS
from collections import namedtuple
sha="959cfe42c4a236c159d9342594d5e7b4e7bd36fe"
src=subprocess.check_output(["git","-C",sys.argv[1],"show",sha+":python/sglang/srt/managers/schedule_policy.py"]).decode()
want={"_select_prefill_admission","_add_chunked_req","ceil_paged_tokens","floor_chunked_tokens","grid_continuation_limit","_update_prefill_budget"}
methods={x.name:x for x in ast.walk(ast.parse(src)) if isinstance(x,ast.FunctionDef) and x.name in want}
assert methods.keys()==want
class Sim:
 page_size=logical_page_size=per_req_token_overhead=128
 exact_chunk_fill=strict_chunk_grid=False
 mamba_chunk_grid=1
 dllm_config=kv_shard_granule=prefill_delayer_single_pass=chunked_req_limit=None
 log_hit_tokens=log_input_tokens=log_replay_tokens=0
 memory_budget=NS(requires_final_shape_check=False,available_chunk_tokens=lambda x:x,fit_chunk=lambda *a,**kw:kw['chunk_limit'],reserve=lambda *a,**kw:None)
 def _check_prefill_budget(self,*a,**kw):return True,kw["chunk_limit"]
 def _check_prefill_tile_budget(self,*a):pass
 def _kv_shard_reserve_scratch(self,**kw):return True
 def zero(self,*a,**kw):return 0
 _replay_len=_state_slots_for_req=_request_slot_reserve_for_req=_swa_new_tokens=zero
class Req:
 sampling_params=NS(max_new_tokens=1000)
 retracted_stain=False
 prefix_len=28672
 full_untruncated_fill_ids=range(32768)
 extend_len=property(lambda r:r.extend_end-r.prefix_len)
CLIP_MAX_NEW_TOKENS=4096
_PrefillAdmission=namedtuple("Admission","prefix length new truncated replay limit")
AddReqResult=NS(OTHER=None)
def is_cp_sharded_padded():return False
for n,m in methods.items():
 exec("from __future__ import annotations\n"+ast.unparse(m))
 setattr(Sim,n,globals()[n])
def run(width):
 s=Sim()
 reqs=[Req() for _ in range(4)]
 done=0
 chunks=[]
 while done<4:
  s.rem_chunk_tokens=512-width*done
  s.rem_input_tokens=100000
  s.can_run_list=[]
  step=[]
  while done<4 and s.rem_chunk_tokens>0:
   r=reqs[done]
   if r.prefix_len==28672:
    a=s._select_prefill_admission(r,total_tokens=5096,host_hit_length=0,window_host_hit_lengths={},truncation_align_size=None)
    if a is None:break
    r.extend_end=r.prefix_len+a.length
    s._update_prefill_budget(r.prefix_len,a.length,a.new,False)
   else:
    s._add_chunked_req(r)
   step.append(r.extend_len)
   r.prefix_len=r.extend_end
   if r.prefix_len<32768:break
   done+=1
  assert step
  chunks.append(step)
 assert sum(map(sum,chunks))==4*4096
 return chunks
for w in (1,6,0):
 rows=run(w)
 print(f"deduct={w}   steps={len(rows)}   tokens={sum(map(sum,rows))}")
 for i in range(0,len(rows),8):
  print(f"  {i+1:02}  "+"  ".join("+".join(map(str,r)) for r in rows[i:i+8]))
