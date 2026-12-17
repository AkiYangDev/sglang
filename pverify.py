from pathlib import Path
from collections import Counter
import sys,json,csv,hashlib,sqlite3,io
import numpy as np
tag=sys.argv[1]
f=next(Path(tag).glob('*/performances/*/gsm8k.json'))
stat={k:v["total"] for k,v in json.loads(f.read_text()).items()}
rows=Counter()
hashes=set()
for l in (f.parent/'gsm8k_details.jsonl').open():
    d=json.loads(l)
    rows[(d["success"],d["input_tokens"],d["output_tokens"])]+=1
    hashes.add(hashlib.sha256(d["input"][0]["content"].encode()).hexdigest())
def metrics(s):
    c=Counter()
    for line in Path(tag+'.'+s).read_text().splitlines():
        if line.startswith('sglang:'):
            k=line.split('{')[0].split(':')[1]
            if k in ['num_requests_total','prompt_tokens_total','cached_tokens_total','generation_tokens_total']:
                c[k]+=int(float(line.split()[-1]))
    return c
delta=metrics('after')-metrics('before')
db=sqlite3.connect(next((f.parent/'db_data').glob('*.db')))
pts=[np.load(io.BytesIO(b),allow_pickle=False) for b, in db.execute("SELECT arr_blob FROM numpy_store")]
s,first,e=np.array([(r[0],r[1],r[-1]) for r in pts]).T
dur=e.max()-s.min()
qps=len(pts)/dur
data=dict(stats=stat,unique=len(hashes),row_counts=str(rows),delta=delta,seconds=dur,qps=qps,input_tps=qps*131072,card_tps=qps*16384,ttft_ms=np.mean(first-s)*1000,e2e_ms=np.mean(e-s)*1000)
print(data,flush=True)
n=stat["Total Requests"]
assert len(pts)==n==len(hashes)==stat["Success Requests"] and rows=={(True,131072,1):n}
assert delta["num_requests_total"]==n and delta["prompt_tokens_total"]==131072*n and not delta["cached_tokens_total"] and delta["generation_tokens_total"]==n
assert abs(data["input_tps"]-float(stat['Input Token Throughput'].split()[0]))<0.1
with open(tag+'.rows.csv','w') as out:
    print('start,first,end',file=out)
    for a,b,c in sorted(zip(s,first,e)):print(a,b,c,sep=',',file=out)
Path(tag+'.json').write_text(json.dumps(data,indent=2))
