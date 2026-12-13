import csv,sqlite3,re,glob,sys,collections,json
from pathlib import Path
def link(folder):
 out=[]
 for path in sorted(Path(folder).glob('*_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler*.db')):
  db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
  db.execute('pragma query_only=on')
  rank,dev=db.execute('select * from RANK_DEVICE_MAP').fetchone()
  apis=list(db.execute("select cast(a.startNs as int),cast(a.endNs as int),a.globalTid,s.value,a.callchainId,d.value,t.value from PYTORCH_API a join STRING_IDS s on a.name=s.id left join STRING_IDS d on a.inputShapes=d.id left join STRING_IDS t on a.inputDtypes=t.id where s.value='aten::copy_' or s.value glob 'step*' or s.value='scheduler.run_batch' order by 1"))
  syncs=list(db.execute("select c.startNs,c.endNs,c.globalTid from CANN_API c join STRING_IDS s on c.name=s.id where s.value='aclrtSynchronizeStream' order by c.startNs"))
  for a,b,tid in syncs:
   parents=[p for p in apis if p[2]==tid and p[0]<=a and b<=p[1]]
   copies=[p for p in parents if p[3]=='aten::copy_']
   if not copies:continue
   assert len(copies)==1
   copy=copies[0]
   stack=[s[0].split('/')[-1] for s in db.execute('select s.value from PYTORCH_CALLCHAINS c join STRING_IDS s on c.stack=s.id where c.id=? order by c.stackDepth',(copy[4],))]
   phase=next((p[3].split(' ')[0].replace('step[','') for p in parents if p[3].startswith('step[')),'other')
   out.append(dict(rank=rank,phase=phase,sync_ns=b-a,stack=' <- '.join(stack[:7]),shape=copy[5].replace('\r','').replace('\n',''),dtype=copy[6].replace('\r','').replace('\n','')))
  db.close()
 with open(folder+'/calls.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
 print(len(out),collections.Counter((r['phase'],r['stack'].split(' <- ')[1 if r['stack'].startswith('transfer_to_npu') else 0],r['shape']) for r in out).most_common(10))
for p in sys.argv[1:]:link(p)
