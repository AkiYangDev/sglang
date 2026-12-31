import csv, sys, statistics as st
from pathlib import Path
from collections import defaultdict
from decimal import Decimal as D
def group(name):
 for key,match in [('MegaMoE','mega_moe_impl'),('MegaGate','mega_gate_impl'),('DynamicMxQuant','dynamicmxquant'),('TensorMove','tensormove'),('Attention','attention'),('MHC','mhc'),('Norm','norm'),('MM','matmul'),('Index','index')]:
    if match in name.lower():return key
 return 'Other'
def stats(path):
 rows=list(csv.DictReader(open(path/'prefill/ASCEND_PROFILER_OUTPUT/kernel_details.csv')))
 pairs=[r for r in rows if 'mega_moe_impl' in r['Name']]
 lane=pairs[0]['Stream ID']
 a=sorted((r for r in rows if r['Stream ID']==lane),key=lambda r:D(r['Start Time(us)']))
 ix=[i for i,r in enumerate(a) if 'mega_moe_impl' in r['Name']]
 assert len(ix)==200
 data=[]
 for step in range(5):
    idx=ix[step*40:step*40+40]
    dur=defaultdict(float)
    total=float(D(a[idx[-1]]['Start Time(us)'])+D(a[idx[-1]]['Duration(us)'])-D(a[idx[0]]['Start Time(us)'])-D(a[idx[0]]['Duration(us)']))/1000
    for r in a[idx[0]+1:idx[-1]+1]:
        dur[group(r['Name'])]+=float(r['Duration(us)'])/1000
    dur['gaps']=total-sum(dur.values())
    dur['total']=total
    data.append(dur)
 print(path.name,[round(x['total'],2) for x in data],{k:round(st.median(x[k] for x in data),3) for k in data[0]})
 return data
for t in sys.argv[1:]:stats(Path(t))
