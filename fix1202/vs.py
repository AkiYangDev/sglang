import json
from pathlib import Path as P
from analyze import summarize,report
import sys
ref=P('ref54')
test=P(sys.argv[1])
pairs=report(test,ref)
for p in pairs:
 if p['dst']!='A':continue
 print(p['c'],p['o'])
 for k in ['source','target']:
    a=p[k]
    print(k,'input,output,TTFT(P50),TPOT(avg),E2E(P95)',round(a['input_tps'],2),round(a['output_tps'],2),round(a['ttft_ms'][1],2),round(a.get('tpot_ms',[0])[0],2),round(a['e2e_ms'][2],2))
(test/'vsref.json').write_text(json.dumps(pairs,indent=2))
