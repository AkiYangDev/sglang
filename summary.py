import csv
import random
import statistics as s
from pathlib import Path

with Path('pairs.csv').open() as f:
    rows=list(csv.DictReader(f))
for case in ('tiny','decode8','decode128'):
    filtered=[r for r in rows if r['case']==case and int(r['round'])>0]
    for k in ['TTFT_ms','TPOT_ms','E2E_ms','graph_mean_ms','output_tok_s']:
        a,b=[[float(r[k]) for r in filtered if r['arm']==arm] for arm in ('HT','LL')]
        assert len(a)==len(b)==12
        d=[(y/x-1)*100 for x,y in zip(a,b)]
        rng=random.Random(184)
        boot=sorted(s.median(rng.choices(d,k=len(d))) for _ in range(5000))
        print(case,k,f"{s.median(a):.4f} -> {s.median(b):.4f}  {s.median(d):+.2f}% [{boot[124]:+.2f},{boot[4874]:+.2f}] n={len(d)}")
