from pathlib import Path
import ast,sys,torch,itertools
from types import SimpleNamespace as NS
path='python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py'
def load(d):
 src=ast.parse(Path(d,path).read_text())
 ns={'torch':torch,'ForwardBatch':object,'is_npu_arch35':lambda:arch}
 methods=['_refresh_graph_seq_metadata','_dsv41_qli_kv_lens']
 for m in ast.walk(src):
  if isinstance(m,ast.FunctionDef) and m.name in methods:
   exec(compile(ast.Module([m],[]),d,'exec'),ns)
 return [ns[n] for n in methods]
A,B=map(load,sys.argv[1:])
class Worker:
 def _seq_lens_cpu_int_view(self,n):
  self.copies+=1
  return torch.zeros(n,dtype=torch.int32)
def run(fn,w,ctx,l):
 fm=NS(dsv41_live_mask_buf=torch.zeros(ctx.bs*ctx.tokens_per_bs,dtype=torch.bool),actual_seq_lengths_kv=torch.empty(ctx.bs,dtype=torch.int32))
 ctx.fm=w.forward_metadata=fm
 w.copies=0
 ctx.live_seq_lens_cpu=l
 ctx.live_seq_lens=l.int()
 ctx.final_seq_lens_cpu=l+ctx.tokens_per_bs
 batch=NS(seq_lens=l,batch_size=ctx.bs,forward_mode=ctx.graph_mode)
 fn[0](w,ctx)
 q=fn[1](w,batch)
 return (fm.dsv41_live_mask_buf,fm.actual_seq_lengths_kv,fm.seq_lens_cpu_int,q,q//2,q%2),w.copies
checks=0
for arch,mirrorless,v41,ds,cpu in itertools.product([False,True],repeat=5):
 w=Worker();w._dsv4_is_v41_model=v41;w._is_dspark_algorithm=ds;w.needs_cpu_seq_lens=cpu
 for bs,n in itertools.product([1,2,8,56],[4,5]):
  ctx=NS(mirrorless=mirrorless,bs=bs,tokens_per_bs=n,device='cpu',graph_mode=NS(is_target_verify=lambda:True),ragged_layout=None)
  for r in sorted({0,1,bs//2,bs-1,bs}):
   l=torch.tensor([1,2,127,128,129,131071,131072,132095]*(bs//8+1))[:bs]
   l[r:]=0
   a,ac=run(A,w,ctx,l); b,bc=run(B,w,ctx,l)
   assert all(torch.equal(x,y) and x.dtype==y.dtype for x,y in zip(a,b))
   assert ac==1 and bc==int(not(arch and mirrorless and ds and v41 and not cpu))
   checks+=1
print('metadata cases',checks,'ok')


