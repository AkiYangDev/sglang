from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,json,requests,hashlib
raw=Path("normal.jsonl").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="b75133200ccc48a27186085b391df36241a21c5f35ac39881f200014e1500124"
questions=[json.loads(x)["question"] for x in raw.splitlines()]
def prime(rank):
    t=time.monotonic()
    s=requests.Session()
    s.trust_env=False
    body=dict(model='dsv4',messages=[dict(role="user",content=questions[(rank+wave)%2])],max_tokens=1,ignore_eos=True,temperature=0,stream=False,return_cached_tokens_details=True,routed_dp_rank=rank)
    r=s.post("http://127.0.0.1:30000/v1/chat/completions",json=body,timeout=900)
    if r.status_code!=200:raise RuntimeError((rank,r.status_code,r.text[:240]))
    response=r.json()
    usage=response["usage"]
    print(json.dumps(dict(wave=wave,rank=rank,seconds=round(time.monotonic()-t,3),usage=usage,msg=str(response["choices"][0]["message"])[:145])),flush=True)
    assert usage["prompt_tokens"]==131072 and usage["completion_tokens"]==1
    assert (usage.get("prompt_tokens_details") or {}).get("cached_tokens",0)==0
with ThreadPoolExecutor(max_workers=8) as pool:
    for wave in range(2):
        list(pool.map(prime,range(8)))
