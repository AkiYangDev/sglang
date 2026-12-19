import json,random,string,urllib.request
from concurrent.futures import ThreadPoolExecutor
letters=random.Random(100).choices(string.ascii_lowercase,k=922*128-2)
def send(pages):
    text="Question: "+" ".join(letters[:pages*128-2])+" Z"
    data=json.dumps(dict(model="dsv4",prompt=text,max_tokens=1,temperature=0,ignore_eos=True)).encode()
    req=urllib.request.Request("http://127.0.0.1:30000/v1/completions",data=data,headers={"Content-Type":"application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=1200) as resp:
        u=json.load(resp)['usage']
        print(pages,u,flush=True)
        assert u['prompt_tokens']==pages*128+1
with ThreadPoolExecutor(8) as pool:
    for pages in (96,192,288,384,480,576,672,768,864,921,922):
        list(pool.map(send,[pages]*8))

# Independent, unmeasured suffixes. Run at most one request per DP rank
# before admitting pairs, so the dynamic EPLB sees typical expert routing.
import os,re
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.environ.get("MODEL_PATH", "/weights") + "/tokenizer.json")
words = sorted(w[1:] for w in tok.get_vocab() if re.fullmatch("Ġ[a-z]{2,6}", w))
assert len(words) == 13359
rng = random.Random(1302)

def send_suffix(prompt):
    data = json.dumps(dict(model='dsv4',prompt="Question: "+prompt,max_tokens=1,
                           temperature=0,ignore_eos=True)).encode()
    req = urllib.request.Request('http://127.0.0.1:30000/v1/completions',data=data,
                                 headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=240) as response:
        u = json.load(response)['usage']
    assert u['prompt_tokens']==131072
    return u['prompt_tokens_details']['cached_tokens']

with ThreadPoolExecutor(8) as pool:
    for step in range(16):
        prompts = [' '.join(letters+rng.choices(words,k=131072-2-len(letters))) for _ in range(8)]
        print('suffix warmup',step+1,list(pool.map(send_suffix,prompts)),flush=True)
