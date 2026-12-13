from pathlib import Path
import json,csv,sys,statistics as st,collections
def summarize(f):
 rows=list(csv.DictReader(open(f+'/steps.csv')))
 def val(x,k):
  return int(x[k]) if x.get(k) else None
 def stat(s):
  if not s:return None
  return dict(n=len(s),avg=round(st.mean(s)/1e6,5),median=round(st.median(s)/1e6,5),max=round(max(s)/1e6,5),min=round(min(s)/1e6,5))
 total=collections.defaultdict(list)
 for r in rows: total[int(r['step'])].append(r)
 for n,items in total.items():assert len(items)==8 and len({x['mode'] for x in items})==1
 decode=[r for r in rows if r['mode']=='decode']
 ext=[r for r in rows if r['mode']=='EXTEND']
 # steady steps both endpoints decode, drop first and neighbours of EXTEND
 steady=[r for r in decode if r['cycle'] and int(r['step'])>1 and all(abs(int(r['step'])-int(t['step']))>1 for t in ext)]
 def collect(rs):
  z={}
  for k in ('cycle','batch','before_draft_sync','before_draft_elapsed','to_draft_graph_sync','submit_delay','DRAFT','VERIFY','get_next_batch_to_run','process_batch_result','recv_requests','DRAFT_pre_sync','VERIFY_pre_sync','DRAFT_memcpy','VERIFY_memcpy','DRAFT_sync_to_graph','VERIFY_sync_to_graph'):
   vs=[val(r,k) for r in rs if r.get(k)]
   if vs:z[k]=stat(vs)
  for p in ('DRAFT','VERIFY'):
   z[p+'_count']=dict(collections.Counter(val(r,p+'_sync_count') for r in rs))
  return z
 res={'full_decode':collect(decode),'steady':collect(steady),'extend':collect(ext),'steps':[int(x['step']) for x in steady if x['rank']=='0']}
 res['long_sync_count']=sum(val(x,'DRAFT_pre_sync')>1e6 for x in decode)
 if ext:res['ext_bs']=[int(t['EXTEND_bs']) for t in ext]
 res['streams']={}
 for i in range(8):
  a=[r for r in steady if int(r['rank'])==i]
  if a:res['streams'][i]=[round(st.mean(val(r,k) for r in a)/1e6,4) for k in ('cycle','DRAFT_pre_sync','VERIFY_pre_sync')]
 for k in ('host_start_ns','DRAFT_graph_ns','VERIFY_graph_ns'):
  samples=[]
  for n,rs in total.items():
   if n in res['steps'] and all(r.get(k) for r in rs):
    ts=[val(r,k) for r in rs];samples.append(max(ts)-min(ts))
  res[k+'_spread']=stat(samples)
 Path(f+'/summary.json').write_text(json.dumps(res,indent=2))
 print(f,'steady',res['steps'],'n long',res['long_sync_count'])
 print('bs',res.get('ext_bs'),'extend',res['extend'].get('cycle'))
 print('avg med min max ms')
 for k,v in res['steady'].items():
  if 'n' in v:print(k,*v.values())
  else:print(k,v)
 print('rank',res['streams'])
 print('spreads',*[res[k+'_spread'] for k in ('host_start_ns','DRAFT_graph_ns','VERIFY_graph_ns')])
for f in sys.argv[1:]:summarize(f)

