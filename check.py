"""Recompute latency statistics, paired wave throughput and HBM samples."""
import datetime as dt, json, re, statistics as st, sys, csv, zipfile
from pathlib import Path
from collections import Counter
import types
try:
    import aiohttp
except ImportError:
    sys.modules['aiohttp']=types.ModuleType("aiohttp")
from bench import summarize
def load(d,name):
    return [json.loads(x) for x in (d/name).read_text().splitlines()]
def write(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def micros(s):
    return dt.datetime.fromisoformat(s).timestamp()
def validate(d):
    rows=load(d,'requests.jsonl')
    warm=load(d,'warmup.jsonl')
    assert len(rows)==384 and len(warm)==32
    for r in rows+warm:
        assert (r["input"],r["cached"],r["finish"],r["http"])==(16384,0,"length",200)
        assert r["wave"]==0 or 1<=r["wave"]<=4
        assert r["output"] in [1,128] and r["concurrency"] in [16,32]
        assert r["last_ms"]>=r["ttft_ms"]>0 and r["e2e_ms"]>=r["last_ms"]
        assert r["finish_ms"]<=r["wall_s"]*1000
    expected=json.loads((d/"summary.json").read_text())
    waves=[]; keys=[]; metrics=[]
    for c,n in [(16,1),(32,1),(16,128),(32,128)]:
        group=[x for x in rows if x["concurrency"]==c and x["output"]==n]
        for i in range(1,5):
            wave=[x for x in group if x["wave"]==i]
            assert sorted(x['index'] for x in wave)==list(range(c))
            assert len(set((x["requests_sha256"],x["wall_s"]) for x in wave))==1
            keys.append(wave[0]['requests_sha256'])
            sec=wave[0]['wall_s']
            waves.append(dict(variant=d.name,concurrency=c,output=n,wave=i,wall_s=sec,input_tps=c*16384/sec,output_tps=c*n/sec,sha256=keys[-1]))
        s=summarize(group)
        assert s==expected[f"{c}x{n}"]
        rec=dict(variant=d.name,concurrency=c,output=n)
        for key,val in s.items():
            if isinstance(val,list):rec.update({key+'_'+k:v for k,v in zip(['mean','p50','p95','p99'],val)})
            else: rec[key]=val
        metrics.append(rec)
    write(d/'waves.csv',waves)
    write(d/'latencies.csv',[{k:r.get(k,'') for k in metrics[-1]} for r in metrics])
    log=(d/'selected.log').read_text()
    assert "max_total_num_tokens=262144" in log and "chunked_prefill_size=1024" in log
    assert "npu graph: True" in log
    if "npu graph: False" in log:
        fallback=(d/"graph.log").read_text().splitlines()
        observed=int(re.search(r"(\d+) npu graph: False",log).group(1))
        assert len(fallback)==observed and all("npu graph: False" in ln for ln in fallback)
        print(d.name, "MIXED GRAPH EXECUTION, report separately:",observed,"log entries")
    mpath=d/'memory.jsonl'
    if mpath.exists():
        samples=load(d,'memory.jsonl')
        assert all(len(s['hbm_mb'])==8 for s in samples)
        start=micros(rows[0]['utc'])
        end=micros(rows[-1]['utc'])+rows[-1]['wall_s']
        idle=[s['hbm_mb'] for s in samples if s['end']<micros(warm[0]['utc'])]
        active=[s['hbm_mb'] for s in samples if start<=s['start'] and s['end']<=end]
        assert len(idle)>=2 and len(active)>40,(len(idle),len(active))
        mem=[]
        for i in range(8):
            lines=[x for x in log.splitlines() if f' DP{i} ' in x]
            def num(marker,pattern):
                return float(re.search(pattern,next(x for x in lines if marker in x)).group(1))
            mem.append(dict(rank=i,load_gb=num("Load weight end",r"mem usage=([0-9.]+)"),
                graph_gb=num("Capture target decode",r"mem usage=([0-9.]+)"),
                free_gb=num("Capture target decode",r"avail mem=([0-9.]+)"),
                ready_mb=st.median(x[i] for x in idle),peak_mb=max(x[i] for x in active),
                mean_mb=st.mean(x[i] for x in active),ready_points=len(idle),timed_points=len(active)))
        write(d/'memory.csv',mem)
        print(d.name,'HBM MB',round(st.mean(x["ready_mb"] for x in mem)),round(st.mean(x["peak_mb"] for x in mem)),max(x['peak_mb'] for x in mem))
    print(d.name,'TPS',*[round(x['input_tps'] if x['output']==1 else x['output_tps'],2) for x in metrics])
    return keys

def profile(d):
    with zipfile.ZipFile(d/'ranks.zip') as z:stats=json.loads(z.read('ranks.json'))
    traces=[]
    for stage in ['prefill','decode']:
        stages=[x for x in stats if x['stage']==stage]
        assert sorted(r['rank'] for r in stages)==list(range(8))
        modes=Counter(m for r in stages for m in r["steps"])
        spans=[]; kernels=[]; gate=[]; sequences=Counter()
        for sample in stages:
            calls=sample['calls']
            assert len(calls)==200 and len(sample['streams'])==1, (sample['rank'],len(calls))
            for i,x in enumerate(calls):
                kernels.append(x['kernel_us'])
                if 'span_us' in x:
                    spans.append(x['span_us'])
                    sequences[tuple(x['ops'])]+=1
                    gate.extend([t for op,t in zip(x['ops'],x['durations_us']) if 'megagate' in op.lower().replace('_','')])
            if sample['rank']==0:
                shot=calls[99]
                traces.append(dict(stage=stage,**shot))
        print(stage,modes,len(spans),len(gate),round(st.mean(kernels),3),round(st.mean(spans),3) if spans else '-',sequences.most_common(1))
    (d/'windows.json').write_text(json.dumps(traces,indent=2)+'\n')
if __name__=="__main__":
    baseline=None
    for arg in sys.argv[1:]:
        d=Path(arg);keys=validate(d)
        if baseline is not None:assert keys==baseline
        baseline=keys
        profile(d)
