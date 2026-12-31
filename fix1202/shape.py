from pathlib import Path as P
import sys,re,csv,json,collections as c,statistics as st
root=P(sys.argv[1])
d=c.defaultdict(list)
counts=[-1]*8
for l in open(root/'server.log',errors='replace'):
 m=re.search(r' DP(\d+) TP',l)
 if not m:continue
 rank=int(m[1])
 if 'Cache flushed successfully' in l:counts[rank]+=1
 if 'Prefill batch,' in l:
    b=re.search(r'#new-token: (\d+).*#running-req: (\d+).*throughput \(token/s\): ([\d.]+)',l)
    if b:d[counts[rank],rank].append((int(b[1]),int(b[2]),float(b[3])))
print('flushes',counts)
waves=[]
for fn in ('warmup.jsonl','requests.jsonl'):
 for l in open(root/fn):
    r=json.loads(l)
    if r['index']==0:waves.append(r)
rows=[]
for i,r in enumerate(waves):
 for rank in range(8):
    b=d[i,rank]
    assert sum(x[0] for x in b)==r['input']*r['concurrency']//8,(i,rank,len(b),sum(x[0] for x in b))
    row=dict(rank=rank,arm=r['variant'],wave=r['wave'],concurrency=r['concurrency'],output=r['output'],steps=len(b),full=sum(x[0]==1024 for x in b),with_decode=sum(x[1]>0 for x in b),rate_p50=st.median(x[2] for x in b[1:]),rate_mean=st.mean(x[2] for x in b[1:]))
    rows.append(row)
with (root/'shape.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for mode in ['A','B']:
 for o in (1,128):
    s=[x for x in rows if x['arm']==mode and x['wave'] and x['concurrency']==32 and x['output']==o]
    if s:print(mode,o,len(s),c.Counter((x['steps'],x['full']) for x in s).most_common(3),round(st.mean(x['rate_mean'] for x in s),2))
