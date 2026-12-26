import requests,time,threading,json,concurrent.futures,sys
root=sys.argv[2].rstrip("/")
label=sys.argv[1]
start=time.monotonic()
ready=threading.Event()
def generate(tag,n,out):
    ids=([872,198,791,4062,315,279,1495,374,220,16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21,11]*((n+25)//26))[:n]
    ids[0]=872 if tag=='short' else 894
    assert len(ids)==n
    body=dict(input_ids=ids,stream=True,sampling_params=dict(temperature=0,max_new_tokens=out,ignore_eos=True))
    t=time.monotonic()-start
    events=[]
    with requests.post(root+'/generate',json=body,stream=True,timeout=180) as response:
        response.raise_for_status()
        for raw in response.iter_lines(chunk_size=1):
            if not raw.startswith(b'data: ') or raw.endswith(b'[DONE]'): continue
            x=json.loads(raw[6:])
            m=x['meta_info']
            events.append([time.monotonic()-start,m['completion_tokens']])
            if tag=='short' and events[-1][1]>=16:ready.set()
    result=dict(start=t,events=events,meta=m,ids=x.get('output_ids',[]),text=x.get('text',''))
    print(tag,len(events),len(result['ids']),events[-1],{k:v for k,v in m.items() if k in ('prompt_tokens','completion_tokens','cached_tokens','spec_verify_ct','finish_reason','spec_accept_length')},flush=True)
    return result
requests.get(root+'/flush_cache',timeout=20).raise_for_status()
start=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    a=pool.submit(generate,'short',128,512)
    if not ready.wait(15): raise TimeoutError('short did not reach 16 tokens')
    b=pool.submit(generate,'long',8192,32)
    data=dict(short=a.result(),long=b.result())
with open(label+'.json','w') as f:json.dump(data,f)

