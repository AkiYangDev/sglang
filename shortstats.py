"""Rebuild the paired 16-request measurements for the #105 client."""
import csv
from pathlib import Path as P
out=[]
for n in [28,32]:
    for label,chunk in [('105',1024),('8192',8192)]:
        dirs=[P(f'short{n}/{t}{label}') for t in ['main','combo']]
        if not all((d/'waves.csv').exists() for d in dirs):continue
        a,b=[list(csv.DictReader((d/'waves.csv').open())) for d in dirs]
        assert len(a)==len(b)==36
        for x,y in zip(a,b):
            assert all(x[k]==y[k] for k in ['seed','hash','size','output'])
            assert x['ok']==y['ok']=='16' and x['cached']==y['cached']=='0'
        for i in [24,12,0]:
            x,y=[[float(r['seconds']) for r in items[i:i+12]] for items in [a,b]]
            ins,outs=int(a[i]['size']),int(a[i]['output'])
            tokens=192*(ins if outs==1 else outs)
            out.append(dict(cores=n,rank_rows=chunk//8,input=ins,output=outs,main=tokens/sum(x),
               combo=tokens/sum(y),gain_pct=(sum(x)/sum(y)-1)*100,
               main_batch_ms=sum(x)/12*1000,combo_batch_ms=sum(y)/12*1000,
               faster=sum(u>v for u,v in zip(x,y))))
with open('short-results.csv','w',newline='') as f:
    w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
