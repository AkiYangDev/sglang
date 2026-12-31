import json,sys,statistics as st,random
from pathlib import Path
mean=st.fmean
def quantile(xs, p):
    xs = sorted(xs)
    k = p * (len(xs)-1)
    lo = int(k)
    return xs[lo] + (xs[min(lo+1,len(xs)-1)] - xs[lo])*(k-lo)

def summarize(rows):
    waves = {(r["wave"],r["seed"]):r["wall_s"] for r in rows}
    wall = sum(waves.values())
    metrics = {"n":len(rows), "seconds":wall, "input_tps":sum(x["input"] for x in rows)/wall,
               "output_tps":sum(x["output"] for x in rows)/wall}
    for key in ("ttft_ms","tpot_ms","e2e_ms"):
        xs = [r[key] for r in rows if r[key] is not None]
        if xs:
            metrics[key] = [mean(xs),quantile(xs,.5),quantile(xs,.95),quantile(xs,.99)]
    return metrics


from collections import defaultdict
def getdata(d):
    data=defaultdict(list)
    for l in (d/'requests.jsonl').read_text().splitlines():
        r=json.loads(l)
        assert r['input']==16384 and r['cached']==0 and r['http']==200 and r['finish']=='length'
        assert len(r['output_ids'])==r['output']
        data[r['concurrency'],r['output'],r['wave'],r['variant']].append(r)
    return data
def report(ab,ref=None):
 d=getdata(ab)
 if ref:
    rr=getdata(ref)
    d.update({(*k[:3],'R'):v for k,v in rr.items()})
 out=[]
 for c,o in [(32,1),(16,1),(32,128)]:
    for src,dst in ([('A','B')] if not ref else [('R','A'),('R','B')]):
        reps=sorted(k[2] for k in d if k[:2]==(c,o) and k[3]==src and (c,o,k[2],dst) in d)
        if not reps:continue
        a=[];b=[];deltas=[];ratios=[]
        for i in reps:
            x=d[c,o,i,src];y=d[c,o,i,dst]
            assert len(x)==len(y)==c and [q['index'] for q in x]==[q['index'] for q in y]
            assert all(q['requests_sha256']==x[0]['requests_sha256'] for q in x+y)
            a+=x;b+=y
            ratios.append((x[0]['wall_s'],y[0]['wall_s']))
            deltas.append(100*(ratios[-1][0]/ratios[-1][1]-1))
        tps='input_tps' if o==1 else 'output_tps'
        u,v=summarize(a),summarize(b)
        rng=random.Random(27)
        def pct(s):
            t,z=map(sum,zip(*s));return (t/z-1)*100
        boot=[pct(rng.choices(ratios,k=len(reps))) for _ in range(10000)]
        ci=[round(quantile(boot,p),3) for p in (.025,.975)]
        paired_delta=round(pct(ratios),3)
        print(src,'->',dst,c,o,len(a),round(u[tps],2),round(v[tps],2),paired_delta,'%',ci,'wins',sum(p>0 for p in deltas),len(reps),'same 1st/full',sum(q['output_ids'][0]==r['output_ids'][0] for q,r in zip(a,b)),sum(q['output_ids']==r['output_ids'] for q,r in zip(a,b)),[round(i,2) for i in deltas])
        out.append(dict(src=src,dst=dst,c=c,o=o,source=u,target=v,pct=paired_delta,paired_pct=deltas,boot95=ci))
 return out
if __name__=='__main__':
 d=Path(sys.argv[1])
 r=report(d)
 if len(sys.argv)>2:r+=report(d,Path(sys.argv[2]))
 (d/'paired.json').write_text(json.dumps(r,indent=2))
