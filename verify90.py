import csv, hashlib, io, json, re, sqlite3, sys
from collections import Counter
from pathlib import Path
from statistics import mean
import numpy as np

folder=Path(sys.argv[1])
n=int(sys.argv[2])
c=int(sys.argv[3])
def only(items):
    (item,)=items
    return item

def counts(path):
    text=path.read_text().splitlines()
    keys=['num_requests_total','prompt_tokens_total','cached_tokens_total','generation_tokens_total']
    return Counter({k:sum(int(float(l.split()[-1])) for l in text if l.startswith('sglang:'+k+'{')) for k in keys})

log=Path(str(folder)+'.log').read_bytes()

path=only(folder.glob('*/performances/*/*_details.jsonl'))
details=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
assert len(details)==n and len({r['uuid'] for r in details})==n
dbs={}
rows=[]
for r in details:
    assert r['success'] and r['input_tokens']==131072 and r['output_tokens']==1024
    key=Path(r['db_name']).name
    if key not in dbs:
        db=only(folder.rglob(key))
        dbs[key]=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    ref=r['time_points']['__db_ref__']
    b=dbs[key].execute('select arr_blob from numpy_store where id=?',(ref,)).fetchone()[0]
    times=np.load(io.BytesIO(b),allow_pickle=False)
    assert len(times)>2 and np.isfinite(times).all() and np.all(np.diff(times)>=0)
    start,first,end=map(float,(times[0],times[1],times[-1]))
    extra=r.get('extra_details_data') or {}
    cache=extra.get('prefix_cache_usage',{})
    spec=extra.get('sglang_spec_tokens_details',{})
    levels=extra.get('tiers') or {}
    rows.append(dict(device=levels.get('device'),host=levels.get('host'),storage=levels.get('storage'),id=r['id'],start=start,end=end,ttft_ms=1000*(first-start),
        tpot_ms=1000*(end-first)/1023,e2e_ms=1000*(end-start),
        cached=cache.get('cached_tokens'),length=spec.get('spec_accept_length'),
        correct=spec.get('spec_num_correct_drafts'),proposed=spec.get('spec_num_proposed_drafts'),
        verify=spec.get('spec_verify_ct'),events=len(times)-1))
for conn in dbs.values():conn.close()
rows.sort(key=lambda r:r['start'])
duration=max(r['end'] for r in rows)-rows[0]['start']
events=sorted((r[k],d) for r in rows for k,d in [('start',1),('end',-1)])
cur=peak=0
for _,d in events:
    cur+=d
    peak=max(peak,cur)
assert peak<=c
cached=Counter(str(r['cached']) for r in rows)
delta={str(port):dict(counts(folder/f'{port}.after')-counts(folder/f'{port}.before')) for port in [31151,31152]}
metrics={k:mean(x[k] for x in rows) for k in ['ttft_ms','tpot_ms','e2e_ms']}
tps=n*1024/duration
native={r['Performance Parameters']:float(r['Average'].split()[0]) for r in csv.DictReader(only(path.parent.glob('*.csv')).read_text(encoding='utf-8-sig').splitlines()) if r['Performance Parameters'] in ['TTFT','TPOT','E2EL']}
for key,field in [('TTFT','ttft_ms'),('TPOT','tpot_ms'),('E2EL','e2e_ms')]:
    assert abs(native[key]-metrics[field])<0.051,(native,metrics)
bench=float(re.findall(r'Output Token Throughput\s*│\s*total\s*│\s*([0-9.]+)',log.decode(errors='replace'))[-1])
assert abs(bench-tps)<0.0001,(bench,tps)
spec={}
for key in ['correct','proposed','verify']:
    if all(isinstance(x[key],int) for x in rows):spec[key]=sum(x[key] for x in rows)
if spec.get('proposed') and 'correct' in spec:
    assert all(0<=r['correct']<=r['proposed'] for r in rows)
    spec['acceptance']=spec['correct']/spec['proposed']
if all(isinstance(x['length'],(int,float)) for x in rows):
    spec['AL_mean']=mean(x['length'] for x in rows)
if spec.get('verify'):
    spec['output_per_verify']=n*1024/spec['verify']
summary=dict(case=folder.name,n=n,c=c,peak=peak,seconds=duration,**metrics,output_tps=tps,per_card=tps/16,per_decode_card=tps/8,cached=cached,spec=spec,delta=delta)
tiers={k:sum(r[k] for r in rows) if all(isinstance(r[k],int) for r in rows) else 'NOT_OBSERVED' for k in ('device','host','storage','cached')}
summary['tiers']=tiers
summary['failures']=0
summary['expected_l3']=n*131072*9//10
summary['l3_confirmed']=tiers['storage']==summary['expected_l3'] and tiers['host']==tiers['device']==0 and all(r['storage']==r['cached'] and r['storage'] in (118784,114688) for r in rows)
summary['latency_pass']=metrics['ttft_ms']<7000 and metrics['tpot_ms']<20
print(json.dumps(summary,ensure_ascii=False))
Path(str(folder)+'-verified.json').write_text(json.dumps(summary,indent=2))
with Path(str(folder)+'-rows.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
