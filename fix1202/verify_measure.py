import sys,json,statistics as st
from pathlib import Path as P
from analyze import getdata,summarize
def validate(tag):
 d=P(tag)
 rows=getdata(d)
 modes='AB' if tag=='combo53' else 'A'
 assert sum(map(len,rows.values()))==448*len(modes)
 assert len(rows)==16*len(modes)
 assert len((d/'warmup.jsonl').read_text().splitlines())==32*len(modes)
 print(tag)
 for mode in modes:
    for c,o,waves in [(16,1,4),(32,1,8),(32,128,4)]:
        a=[rows[c,o,r,mode] for r in range(1,waves+1)]
        assert all(len(x)==c for x in a)
        s=summarize(sum(a,[]))
        print(mode,c,o,round(s['input_tps' if o==1 else 'output_tps'],2),round(s['ttft_ms'][1],1),round(s.get('tpot_ms',[0])[0],2),round(s['e2e_ms'][2],1),[round(x[0]['wall_s'],3) for x in a])
 log=(d/'selected.log').read_text()
 assert 'npu graph: True' in log 
 if 'npu graph: False' in log:print('mixed graphs', [l for l in log.splitlines() if 'npu graph:' in l])
 m=[json.loads(l) for l in (d/'memory.jsonl').read_text().splitlines()]
 print('HBM sampled peak, entire ready-to-profiling window', round(st.mean(max(z['hbm_mb'][i] for z in m if len(z['hbm_mb'])==8) for i in range(8)),2))
for k in sys.argv[1:]:validate(k)
