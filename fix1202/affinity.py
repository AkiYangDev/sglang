"""EP8 post-start affinity experiment on the single measured host topology."""
import asyncio, os, re, sys, json
from pathlib import Path
import aiohttp
from bench import wave,url

def ranks(root):
    log=(root/'server.log').read_text(errors='replace')
    tasks={int(r):int(pid) for r,pid in re.findall(r' DP([0-7]) TP\1 EP\1 PID([0-9]+)\]',log)}
    assert sorted(tasks)==list(range(8)) and len(set(tasks.values()))==8
    for pid in tasks.values():
        assert Path(f'/proc/{pid}/comm').read_text().startswith('sglang::schedul')
    return tasks

def threads(tasks):
    for rank,pid in tasks.items():
        for thread in Path(f'/proc/{pid}/task').iterdir():
            yield rank,int(thread.name)

def cpus(r):
    # On this machine, npu-smi info -t topo reports 288-383 on 0-3 and 96-191 on 4-7.
    i=(288 if r<4 else 96)+24*(r%4)
    return set(range(i,i+24))

def adjust(tasks,pinned,restore):
    count=[0]*8
    for r,t in threads(tasks):
        try:
            old=os.sched_getaffinity(t)
            if t not in restore:
                if old not in [set(range(384)),cpus(r)]:continue
                restore[t]=set(range(384))
            desired=cpus(r) if pinned else restore[t]
            if old!=desired:os.sched_setaffinity(t,desired)
            assert os.sched_getaffinity(t)==desired
            count[r]+=1
        except ProcessLookupError:continue
    assert min(count)>0
    return count

async def experiment(root):
    tasks=ranks(root)
    assert all(os.sched_getaffinity(pid)==set(range(384)) for pid in tasks.values())
    restore={}
    with open('/tmp/armab','r+b') as f:f.write(b'A')
    dest=root/'cpu'
    dest.mkdir()
    headers={'Authorization':'Bearer '+os.environ['SGLANG_ADMIN_API_KEY']}
    print('Affinity A=original B=24 local CPUs per rank, post-scale, LL28',flush=True)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as session:
            for rep in range(1,7):
                for out in ([1,128] if rep<=4 else [1]):
                    for mode in ('AB' if rep%2 else 'BA'):
                        async with session.post(url+'/flush_cache?timeout=12',headers=headers) as r:
                            assert r.status==200
                            await r.read()
                        count=adjust(tasks,mode=='B',restore)
                        with (dest/'binding.jsonl').open('a') as f:
                            print(json.dumps(dict(rep=rep,out=out,mode=mode,threads=count)),file=f)
                        await asyncio.sleep(.4)
                        print(mode,end=' ')
                        await wave(session,mode,32,out,rep,100000*rep+32000+out,dest)
    finally:
        adjust(tasks,False,restore)
        assert all(os.sched_getaffinity(pid)==set(range(384)) for pid in tasks.values())
        print('RESTORED scheduler affinity',flush=True)
    print('PASS affinity',flush=True)
if __name__=='__main__':
    asyncio.run(experiment(Path(sys.argv[1])))
