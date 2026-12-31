from pathlib import Path
from analyze import quantile
import zipfile,io
from collections import defaultdict
import json, csv,statistics as st
db=defaultdict(list)
for r in csv.DictReader(open('../tables/intervals.csv')):
    if r['tag'] not in ['combo28','ref28','combo35','ref36']:continue
    db[r['tag'],r['stage']].append(r)
with open('kernel.csv','w',newline='') as out:
 w=csv.writer(out)
 w.writerow(['tag','stage','cores','LL','layers','moe_p50','gate_p50','nonkernel_p50','interval_p50','interval_p95','interval_2_40_p50','interval_first_p50','sequence'])
 for (t,ph),rs in db.items():
    ops=[r for r in csv.DictReader(io.StringIO(zipfile.ZipFile(f'../{t}/rank0.zip').read(f'{ph}/ASCEND_PROFILER_OUTPUT/kernel_details.csv').decode('utf-8-sig'))) if 'mega_moe_impl' in r['Name']]
    cfg={(o['Block Num'],o['Name'].split('ELb')[1][0]) for o in ops}
    assert len(ops)==200 and len(cfg)==1 and len(rs)==1600
    pct=lambda v,p:round(quantile(v,p),3)
    median=lambda it:round(st.median(it),3)
    vals=[float(r['span_us']) for r in rs]
    v=[t,ph,*cfg.pop(),len(rs),median(float(r['kernel_us']) for r in rs),median(float(r['gate_us']) for r in rs),median(float(r['span_us'])-float(r['kernel_us']) for r in rs),median(vals),pct(vals,.95),median(float(r['span_us']) for r in rs if r['layer']!='1'),median(float(r['span_us']) for r in rs if r['layer']=='1'),st.mode(r['sequence'] for r in rs)]
    print(*v[:-1]);w.writerow(v)
