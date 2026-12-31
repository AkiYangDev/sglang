from pathlib import Path as P
import csv, json
from analyze import getdata,report
def check(path,outputs):
    d=getdata(path)
    ref=getdata(P('combo55'))
    for out,n in outputs.items():
        for i in range(1,n+1):
            for arm in 'AB':
                a=d[32,out,i,arm]
                b=ref[32,out,i,'A']
                assert len(a)==len(b)==32
                assert all(r['requests_sha256']==b[0]['requests_sha256'] for r in a)
    assert len(d)==2*sum(outputs.values())
    pairs=report(path)
    (path/'paired.json').write_text(json.dumps(pairs,indent=2))
    return pairs
if __name__=='__main__':
    root=P('combo57')
    check(root,{1:8})
    if (root/'cpu/binding.jsonl').exists():
        b=[json.loads(l) for l in (root/'cpu/binding.jsonl').read_text().splitlines()]
        assert len(b)==20 and all(min(i['threads'])>0 for i in b)
        assert 'RESTORED scheduler affinity' in (root/'terminal.log').read_text()
        check(root/'cpu',{1:6,128:4})
