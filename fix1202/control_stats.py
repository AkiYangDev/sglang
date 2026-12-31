from pathlib import Path
import json, itertools, sys
def read(t):
    data=[json.loads(row) for row in (Path(t)/'control.jsonl').read_text().splitlines()]
    for row in data:
        assert len(row['results'])==row['c']
        assert all(r['rank']==i%8 for i,r in enumerate(row['results'])) or all(r['rank'] is None for r in row['results'])
    return data
def comp(a,b):
 assert a['sha256']==b['sha256']
 v=list(zip(a['results'],b['results']))
 print(a['c'],a['mode']+str(a['k']),b['mode']+str(b['k']),sum(x['out'][1]==y['out'][1] for x,y in v),sum(x['out']==y['out'] for x,y in v),sum(x['top']==y['top'] for x,y in v),round(max(abs(x['out'][0]-y['out'][0]) for x,y in v),5))
data=read(sys.argv[1])
print('rows arm_a arm_b same_token same_token_and_lp same_top3_with_lp max_abs_delta_top1lp')
for c in (8,32,1):
 d=[r for r in data if r['c']==c]
 for a,b in itertools.combinations(d,2):comp(a,b)
 if len(sys.argv)>2:
    ref=[r for r in read(sys.argv[2]) if r['c']==c]
    if ref:
        for r in ref:r['mode']='R'
        if len(ref)>1:comp(*ref[:2])
        for a in d[:2]:comp(a,ref[0])
