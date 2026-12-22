import json, random, re, string
from pathlib import Path
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/weights/tokenizer.json')
words=sorted(s[1:] for s in tok.get_vocab() if re.fullmatch("Ġ[a-z]{2,6}",s))
assert len(words)==13359, 'Check the tokenizer version'
prefix=random.Random(100).choices(string.ascii_lowercase,k=922*128-2)
def make(tag,count,seed,out):
    rng=random.Random(seed)
    with Path(tag+'.jsonl').open('x') as f:
        for i in range(count):
            head=prefix if seed==0 or i%5 not in (0,3) else prefix[:-128]
            tail=rng.choices(words,k=131072-6-len(head))
            prompt=' '.join(head+tail)
            f.write(json.dumps(dict(question=prompt,answer="",max_tokens=out))+'\n')
    print(tag,count,flush=True)
make("pwarm",8,0,1)
make("w6",8,215,1)
make("link6",64,412,1)
make("d6c120",480,413,1024)
make("c100",400,600,1024)
make("h120",480,414,1024)
make("h160",640,415,1024)
make("h140",560,416,1024)
make("r140",560,417,1024)
