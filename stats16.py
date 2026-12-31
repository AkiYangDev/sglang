import csv, json, statistics as st, zipfile
from pathlib import Path
from collections import Counter
from check import write, validate, profile
from bench import quantile
import sys
tags=sys.argv[1:] or ['main1','combo2']
def ops(op):
    low=op.lower().replace('_','')
    if 'megagate' in low:return 'MegaGate'
    if 'megamoe' in low and 'deep' in low:return 'DeepGEMM MegaMoE'
    return op
def loadcsv(p):
    return list(csv.DictReader(p.open()))
phases=[]; values=[]; footprints=[]; changes=[];events=[]
keys=None
for name in tags:
    d=Path(name)
    current=validate(d)
    if keys is None:keys=current
    assert keys==current
    for row in loadcsv(d/'latencies.csv'):
        values.append(row)
    if (d/'memory.csv').exists():
        mem=loadcsv(d/'memory.csv')
        v={k:st.mean(float(r[k]) for r in mem) for k in mem[0] if k!='rank'}
        footprints.append(dict(tag=name,**v,worst_mb=max(int(r['peak_mb']) for r in mem)))
    stats=json.loads(zipfile.ZipFile(d/'ranks.zip').read('ranks.json'))
    assert len(stats)==16
    for stage in ('prefill','decode'):
        ranks=[s for s in stats if s['stage']==stage]
        assert len(ranks)==8
        samples=[]; steps=Counter()
        for s in ranks:
            steps.update(s['steps'])
            assert len(s['calls'])==200 and len(s['streams'])==1
            for i,r in enumerate(s['calls']):
                assert 'span_us' in r
                seq=[ops(x) for x in r['ops']]
                assert sum('mega' in x.lower() and 'moe' in x.lower() for x in seq)==1
                event=dict(tag=name,stage=stage,rank=s['rank'],step=i//40+1,layer=i%40+1,
                    start_ns=r['timestamp_ns'],span_us=r['span_us'],kernel_us=r['kernel_us'],
                    gate_us=sum(t for op,t in zip(seq,r['durations_us']) if op=='MegaGate'),
                    select_count=seq.count('SelectV2'),
                    select_us=sum(t for op,t in zip(seq,r['durations_us']) if op=='SelectV2'),
                    sequence=' > '.join(seq))
                events.append(event)
                samples.append(event)
        spans=[r['span_us'] for r in samples]
        kernels=[r['kernel_us'] for r in samples]
        count=Counter(r['sequence'] for r in samples)
        common,hits=count.most_common(1)[0]
        phases.append(dict(tag=name,stage=stage,steps=str(steps),intervals=len(samples),
            gate_hits=sum('MegaGate' in r['sequence'] for r in samples),
            select_count=sum(r['select_count'] for r in samples),
            select_sum_p50=st.median(r['select_us'] for r in samples),
            kernel_p50=st.median(kernels),
            span_p50=st.median(spans),span_p95=quantile(spans,.95),span_max=max(spans),
            first_layer_p50=st.median(spans[::40]),other_layers_p50=st.median([v for i,v in enumerate(spans) if i%40]),
            common=common,common_count=hits))
        print(name,stage,steps,round(st.median(spans),2),round(quantile(spans,.95),2),common)
dest=Path("tables")
dest.mkdir(exist_ok=True)
write(dest/"phases.csv",phases)
write(dest/"latencies.csv",values)
if footprints:write(dest/"memory.csv",footprints)
write(dest/"intervals.csv",events)
write(dest/"waves.csv",[r for name in tags for r in loadcsv(Path(name)/'waves.csv')])
def comparisons():
    yield 'main3','combo2'
    yield 'main3','route2'
    yield 'main3','combo35'
    yield 'main3','ref36'
    yield 'combo2','combo35'
    yield 'ref36','combo35'
    yield 'ref37','combo35'
    yield 'main3','ref37'
    for arch,main in [('32','main3'),('28','main28')]:
        stack,ref,gate,moe,plain,route=[k+arch for k in ['combo','ref','gate','moe','plain','route']]
        if arch=='32':
            route='route2'
            yield 'combo2',stack
        else:
            yield main,route
        yield main,ref
        yield main,stack
        yield ref,stack
        yield route,plain
        yield plain,gate
        yield plain,moe
        yield gate,stack
        yield moe,stack
for a,b in comparisons():
    if a not in tags or b not in tags: continue
    for c,n in [('16','1'),('32','1'),('16','128'),('32','128')]:
        def series(tag):
            return [float(row['wall_s']) for row in loadcsv(Path(tag)/'waves.csv') if row['concurrency']==c and row['output']==n]
        A=series(a);B=series(b)
        diffs=[100*(x/y-1) for x,y in zip(A,B)]
        changes.append(dict(baseline=a,test=b,concurrency=c,output=n,tps_delta_pct=100*(sum(A)/sum(B)-1),
            waves_faster=sum(x>0 for x in diffs),min_pct=min(diffs),max_pct=max(diffs),wave_deltas_pct=diffs))
if changes:write(dest/'changes.csv',changes)

