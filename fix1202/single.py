from bench import *
import os
async def run(dest):
    arm=Path('/tmp/armab')
    arm.write_bytes(b"A")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        async def sample(rep,c,out,mode):
            with arm.open("r+b") as f:f.write(mode.encode())
            async with session.post(url+'/flush_cache?timeout=12',headers={'Authorization':'Bearer '+os.environ['SGLANG_ADMIN_API_KEY']}) as r:
                assert r.status==200, (r.status, await r.text())
                await r.read()
            print(mode,end=' ')
            return await wave(session,mode,c,out,rep,100000*rep+c*1000+out,dest)
        print("Single arm, same inputs")
        for mode in 'A':
            await sample(0,32,128,mode)
        for rep in range(1,9):
            pairs=[(32,1)]
            if rep<=4:pairs+=[(16,1),(32,128)]
            for c,out in pairs:
                await sample(rep,c,out,"A")
        print("PASS single",flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1])
    asyncio.run(run(dest))
    from capture_steps import capture
    capture(dest)
