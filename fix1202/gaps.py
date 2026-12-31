from decimal import Decimal as D
from pathlib import Path
import csv, json, zipfile, statistics as st, hashlib
out=[]
for tag in ['ref54','combo55']:
    root=Path(tag)
    with zipfile.ZipFile(root/'rank5.zip') as z:
        z.extractall(root/'rank5')
    t=root/'rank5/prefill/ASCEND_PROFILER_OUTPUT'
    rank=next(r for r in json.loads(zipfile.ZipFile(root/'ranks.zip').read('ranks.json')) if r['stage']=='prefill' and r['rank']==5)
    for name,key in [('kernel_details.csv','csv'),('trace_view.json','trace')]:
        assert hashlib.sha256((t/name).read_bytes()).hexdigest()==rank[key+'_sha256']
    data=json.loads((t/'trace_view.json').read_text(),parse_float=D)
    finish={(e['tid'],D(e['ts'])):e['id'] for e in data if e.get('cat')=='HostToDevice' and e['ph']=='f'}
    start={e['id']:D(e['ts']) for e in data if e.get('cat')=='HostToDevice' and e['ph']=='s'}
    with open(t/'kernel_details.csv') as f:
        lane=[x for x in csv.DictReader(f) if x['Stream ID']==rank['streams'][0]]
    def ts(i):return D(lane[i]['Start Time(us)'].strip())
    def end(i):return ts(i)+D(lane[i]['Duration(us)'])
    lane.sort(key=lambda x:D(x['Start Time(us)'].strip()))
    seq=[i for i,x in enumerate(lane) if 'mega_moe_impl' in x['Name']]
    assert len(seq)==200
    batch=[]
    for j,i in enumerate(seq):
        if j%40==0:continue
        assert ts(i)*1000==int(rank['calls'][j]['timestamp_ns'])
        assert lane[i-2]['Type']=='DynamicMxQuant' and lane[i-4]['Type']=='RmsNorm' and lane[i+1]['Type']=='MhcPost'
        item=dict(tag=tag,step=j//40+1,layer=j%40+1)
        for k,op in enumerate(['gate','quant','copy','moe','post'],i-3):
            item['gap_'+op]=float(ts(k)-end(k-1))
            if op in ['quant','copy']:
                h=start.get(finish.get((int(rank['streams'][0]),ts(k))))
                item[op+'_host_after_prev_end']=None if h is None else float(h-end(k-1))
        item['total_gap']=sum(v for k,v in item.items() if k.startswith('gap_'))
        batch.append(item)
    out+=batch
    for f in list(batch[0])[3:]:
        vals=[r[f] for r in batch if r[f] is not None]
        if vals:print(tag,f,len(vals),round(st.mean(vals),2),round(st.median(vals),2),sum(v>0 for v in vals))
    print('large gaps',sum(r['total_gap']>60 for r in batch))
    print([int(rank['calls'][k]['timestamp_ns']) for k in [99,100]])
    print(sorted(batch,key=lambda r:r['total_gap'])[len(batch)*3//4])
with open('rank5_gaps.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
