import json,statistics as st,datetime as dt
from pathlib import Path
from analyze import getdata
def examine(path):
    path=Path(path)
    d=getdata(path)
    m=[json.loads(x) for x in (path/'memory.jsonl').read_text().splitlines()]
    intervals=[]
    for a in d.values():
        r=a[0]
        t=dt.datetime.fromisoformat(r['utc']).timestamp()
        intervals.append((t,t+r['wall_s']))
    samples=[z['hbm_mb'] for z in m if len(z['hbm_mb'])==8 and any(s<=z['start'] and z['end']<=e for s,e in intervals)]
    assert all(any(len(z['hbm_mb'])==8 and s<=z['start'] and z['end']<=e for z in m) for s,e in intervals)
    print(path,'samples within waves',len(samples),'avg card max MB',round(st.mean(map(max,zip(*samples))),1))
    times=[d[(32,1,i,'A')][0]['wall_s'] for i in range(1,9)]
    print('C32 16K/1',*[round(32*16384/t,1) for t in times])
    return times
if __name__=='__main__':
    a,b=map(examine,['ref54','combo55'])
    for i,j in [(0,4),(4,8),(0,8)]:
        t,u=[st.mean(v[i:j]) for v in [a,b]]
        print(i+1,j,round(32*16384/t,2),round(32*16384/u,2),round((t/u-1)*100,3),'%',round((u-t)*1000,2),'ms/wave',round((u-t)*1e6/64/40,2),'us/layer equivalent')
