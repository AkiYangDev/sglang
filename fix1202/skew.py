import zipfile, json, csv, statistics as st
from pathlib import Path
def read(t):
 samples=json.loads(zipfile.ZipFile(t/'ranks.zip').read('ranks.json'))
 for phase in ['prefill','decode']:
    ss=[s['calls'] for s in sorted(samples,key=lambda s:s['rank']) if s['stage']==phase]
    assert len(ss)==8 and all(len(s)==200 for s in ss)
    # Compare only steps whose layer completion times align on all ranks.
    def finish(o):return int(o["timestamp_ns"])+round(1000*o["kernel_us"])
    def step_key(s,i):return finish(s[40*i])
    common=[]
    for i in range(5):
        t0=step_key(ss[0],i)
        ids=[min(range(5),key=lambda j:abs(step_key(s,j)-t0)) for s in ss]
        group=[s[40*j:40*j+40] for j,s in zip(ids,ss)]
        spread=[(max(map(finish,ops))-min(map(finish,ops)))/1000 for ops in zip(*group)]
        if max(spread)<1000:common.append((ids,group,max(spread)))
    print(t.name,phase,'aligned',[(ids,round(spread)) for ids,_,spread in common])
    assert common
    ss=[[op for _,g,_ in common for op in g[r]] for r in range(8)]
    data=[]
    for i,ops in enumerate(zip(*ss)):
        x=[int(o['timestamp_ns']) for o in ops]
        y=[int(o['timestamp_ns'])+round(o['kernel_us']*1000) for o in ops]
        data.append(dict(tag=t.name,stage=phase,step=i//40+1,per_rank_step=[j+1 for j in common[i//40][0]],layer=i%40+1,enter_skew=(max(x)-min(x))/1000,finish_skew=(max(y)-min(y))/1000,after_last_entry=(max(y)-max(x))/1000,mean_us=st.mean(o['kernel_us'] for o in ops),median_us=st.median(o['kernel_us'] for o in ops)))
    for first in [True,False]:
        rows=[r for r in data if (r['layer']==1)==first]
        print(t.name,phase, '1' if first else '2-40',*[round(st.median(r[k] for r in rows),1) for k in ('enter_skew','finish_skew','after_last_entry','median_us')])
    yield from data

for out,base,tests in [
    ('rank_skew.csv',Path('..'),('combo28','ref28','combo35','ref36')),
    ('rank_latest.csv',Path('.'),('ref54','combo55','combo53')),
]:
    rows=[r for t in tests for r in read(base/t)]
    with open(out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
