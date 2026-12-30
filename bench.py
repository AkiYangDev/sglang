"""Single batched /generate request per round, paired by token input and seed."""
import hashlib
import json
import os
from pathlib import Path
import random
import statistics as stats
import sys
import time

import requests

url = 'http://127.0.0.1:30168'
size, length, n = map(int, sys.argv[1:4])


def batch(seed, out_len, label):
    rng = random.Random(seed)
    prompts = [rng.choices(range(1000, 20000), k=size) for _ in range(n)]
    digest = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    payload = dict(input_ids=prompts, sampling_params=dict(
        temperature=0, ignore_eos=True, max_new_tokens=out_len), stream=True)
    body = json.dumps(payload).encode()
    first, last, rows = {}, {}, {}
    start = time.perf_counter()
    with requests.post(url + '/generate', data=body, headers={'Content-Type': 'application/json'},
                       stream=True, timeout=1200) as response:
        if not response.ok:
            print(response.status_code, response.text[:500], flush=True)
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1024):
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                break
            now = time.perf_counter() - start
            d = json.loads(line[5:])
            if 'error' in d:
                raise RuntimeError(str(d['error'])[:250])
            m = d['meta_info']
            i = d['index']
            count = m['completion_tokens']
            if count:
                if i not in first:
                    assert count == 1, (i,count)
                    first[i] = now
                if count == out_len and i not in last:
                    last[i] = now
            if m.get('finish_reason'):
                assert (m['prompt_tokens'],count,m['cached_tokens'],m.get('num_retractions',0),
                        m['finish_reason']['type']) == (size,out_len,0,0,'length'), (i,count,m['finish_reason'])
                assert i not in rows
                rows[i] = dict(index=i, dp=m.get('dp_rank'), ttft=first[i], last=last[i],
                               e2e=now, server_e2e=m.get('e2e_latency'), cached=m['cached_tokens'],
                               retracted=m.get('num_retractions',0), output_len=count,
                               output_sha256=hashlib.sha256(json.dumps(d['output_ids']).encode()).hexdigest())
    elapsed = time.perf_counter() - start
    assert sorted(rows) == list(range(n)),len(rows)
    ttft=stats.mean(first.values())*1000
    tpot=(stats.mean(last.values())-stats.mean(first.values()))*1000/(out_len-1) if out_len>1 else None
    print(f'{label} seed={seed} requests={n} {size}/{out_len} elapsed_s={elapsed:.6f} input_tok_s={size*n/elapsed:.3f} output_tok_s={out_len*n/elapsed:.3f} ttft_ms={ttft:.3f} tpot_ms={round(tpot,3) if tpot is not None else "NA"} e2e_ms={1000*stats.mean(r["e2e"] for r in rows.values()):.3f} cached=0 retracted=0',flush=True)
    with open("results.jsonl","a") as f:
        print(json.dumps(dict(seed=seed,label=label,input_sha256=digest,n=n,size=size,length=out_len,
            seconds=elapsed,rows=[rows[i] for i in range(n)])),file=f)


if __name__ == '__main__':
    assert not Path('results.jsonl').exists()
    print('start',size,length,n,flush=True)
    batch(1000,min(32,length),'warmup')
    Path("measuring").touch()
    for seed in range(1001,1005):
        batch(seed,length,'measure')
    Path("measuring").unlink()
    print("MEASURED",flush=True)
    if size == 16384 and os.environ.get("COLLECT", "1") == "1":
        headers={"Authorization":"Bearer "+os.environ['SGLANG_ADMIN_API_KEY']}
        result=requests.post(url+"/start_profile", headers=headers, json=dict(
            output_dir=str(Path("profile").resolve()), num_steps=4,profile_by_stage=True,
            with_stack=False,record_shapes=False), timeout=180)
        result.raise_for_status()
        batch(1010,1,"profile")
        time.sleep(15)
    print("DONE",flush=True)
