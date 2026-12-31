import asyncio, aiohttp, random, json, os, hashlib, time
from pathlib import Path
from bench import url
async def control(dest):
    headers={'Authorization':'Bearer '+os.environ['SGLANG_ADMIN_API_KEY']}
    split=dest.name=='combo53'
    seq='ABBA' if split else 'AA'
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        async def once(index,ids):
            body={'input_ids':ids,'routed_dp_rank':index%8,'return_logprob':True,
                  'logprob_start_len':-1,'top_logprobs_num':3,
                  'sampling_params':dict(temperature=0,max_new_tokens=1,ignore_eos=True)}
            async with session.post(url+'/generate',json=body) as r:
                assert r.status==200,(r.status,(await r.text())[:180])
                m=(await r.json())['meta_info']
                assert m['cached_tokens']==0 and m['completion_tokens']==1 and m['prompt_tokens']==len(ids)
                return dict(i=index,rank=m.get('dp_rank'),out=m['output_token_logprobs'][0][:2],top=[z[:2] for z in m['output_top_logprobs'][0]])
        async def flush():
            async with session.post(url+'/flush_cache?timeout=12',headers=headers) as r:
                assert r.status==200
                await r.read()
        for c in ([8,32,1] if dest.name=="combo55" else [8,32]):
            rng=random.Random(132001)
            inputs=[rng.choices(range(1000,20000),k=16384) for i in range(c)]
            for k,mode in enumerate(seq):
                await flush()
                with open('/tmp/armab','r+b') as f:f.write(mode.encode())
                row=dict(c=c,k=k,mode=mode,sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest())
                t=time.perf_counter()
                row['results']=await asyncio.gather(*(once(i,x) for i,x in enumerate(inputs)))
                row['sec']=time.perf_counter()-t
                with (dest/'control.jsonl').open('a') as f:print(json.dumps(row),file=f)
                print('CONTROL',c,k,mode,round(row['sec'],3),flush=True)
        await flush()
        if split:
            with open('/tmp/armab','r+b') as f:f.write(b'B')
