import csv, json, zipfile, statistics as st
from pathlib import Path
from collections import Counter
from functools import lru_cache

@lru_cache(None)
def traces(tag, phase):
    root=Path('..') if tag in {'ref28','combo28','ref36','combo35'} else Path('.')
    with zipfile.ZipFile(root/tag/'ranks.zip') as z:
        maps=json.loads(z.read('ranks.json'))
    return {s['rank']:s['calls'] for s in maps if s['stage']==phase}

def breakdown(file,tag,phase):
    rows=[r for r in csv.DictReader(open(file)) if r['stage']==phase and r['tag']==tag]
    t=traces(tag,phase)
    intervals=[]
    for r in rows:
        layer=int(r['layer'])
        ops=[t[i][(n-1)*40+layer-1] for i,n in enumerate(json.loads(r['per_rank_step']))]
        start=[int(o['timestamp_ns']) for o in ops]
        end=[s+round(o['kernel_us']*1000) for s,o in zip(start,ops)]
        if layer!=1:
            late=start.index(max(start))
            intervals.append(dict(tag=tag,stage=phase,step=int(r['step']),layer=layer,
                latest=late,until_last_start=(max(start)-last)/1000,
                remaining=(max(end)-max(start))/1000,
                interval=(max(end)-last)/1000,
                staging=(start[late]-int(ops[late]['left_ns']))/1000))
        last=max(end)
    print(tag,phase,len(intervals),'late rank count',sorted(Counter(x['latest'] for x in intervals).items()),'means',*[round(st.mean(x[k] for x in intervals),2) for k in ('interval','until_last_start','remaining','staging')])
    return intervals
data=[]
for file,tags in [('rank_latest.csv',['ref54','combo55','combo53']),('rank_skew.csv',['ref28','combo28','ref36','combo35'])]:
    for tag in tags:
        for phase in ['prefill','decode']:
            data.extend(breakdown(file,tag,phase))
with open('interval_detail.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0])
    w.writeheader()
    w.writerows(data)
