import json, zipfile, csv,statistics as st, sys
from pathlib import Path as P
t=P(sys.argv[1])
with zipfile.ZipFile(t/'rank0.zip') as z:z.extractall(t)
all_ops=json.loads(zipfile.ZipFile(t/'ranks.zip').read('ranks.json'))
windows=[]
for stage in ['prefill','decode']:
 aa=[s for s in all_ops if s['stage']==stage]
 assert sorted(s['rank'] for s in aa)==list(range(8))
 ks=[k for s in aa for k in s['calls']]
 assert len(ks)==1600
 ll={k['name'].split("ELb")[1][0] for k in ks}
 rows=[r for r in csv.DictReader(open(t/stage/'ASCEND_PROFILER_OUTPUT/kernel_details.csv')) if 'mega_moe_impl' in r['Name']]
 print(t,stage,len(ks),'LL',ll,'cores',set(r['Block Num'] for r in rows),'P50 us',st.median(k['kernel_us'] for k in ks),st.median(k['span_us'] for k in ks))
 w=next(s for s in aa if s['rank']==0)['calls'][99]
 windows.append(dict(stage=stage,**w))
(t/'windows.json').write_text(json.dumps(windows,indent=2))
