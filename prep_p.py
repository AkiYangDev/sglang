import json,os,hashlib
from pathlib import Path
from transformers import AutoTokenizer
root=Path.cwd()
model=os.environ['MODEL_PATH']
tok=AutoTokenizer.from_pretrained(model,trust_remote_code=False)
raw=Path("GSM8K.jsonl").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="fb581f0270b25988e071316835842a1c8449f4e27af6fc0f539ef270b987f9ff"
rows=raw.splitlines()
digests=set()
for name,idxs in [('warm',[64]),('p128',range(64))]:
    d=root/name
    d.mkdir(exist_ok=True)
    (d/'train.jsonl').touch()
    with (d/'test.jsonl').open('w') as f:
        for i in idxs:
            s=json.loads(rows[i])['question'].strip()+'\n'
            ids=tok.encode(s,add_special_tokens=False)
            ids=(ids*(131068//len(ids)+2))[:131068]
            for _ in range(5):
                text=tok.decode(ids,skip_special_tokens=True)
                out=tok.encode(text,add_special_tokens=False)
                if len(out)==131068:break
                ids=(out+ids)[:131068]
            assert len(out)==131068,(i,len(out))
            h=hashlib.sha256(text.encode()).hexdigest()
            assert h not in digests
            digests.add(h)
            print(json.dumps({'question':text,'answer':''},ensure_ascii=False),file=f)
    cfg=Path("client_p.in").read_text().replace("DATA_DIR",repr(str(d))).replace("MODEL_DIR",repr(model))
    if name=='warm':cfg=cfg.replace("batch_size=16","batch_size=1")
    (root/(name+'.py')).write_text(cfg)
    print(name,len(idxs),flush=True)
