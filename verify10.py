"""Offline verification. Run python3 verify10.py aligned10.log forced10.log."""
import ast
import json
from pathlib import Path
import sys
from statistics import mean

def check(filename, forced):
    lines = Path(filename).read_text().splitlines()
    data = [json.loads(line) for line in lines if line.startswith('{"device"')]
    assert len(data) == 48
    for item in data:
        assert item['rank'] == item['sent_rank']
        assert item['prompt'] == 131072 and item['output'] == 1
        assert 0 < item["ttft_ms"] <= item["e2e_ms"]
    assert all(x['stage']=='prime' and x['cached_tokens']==0 for x in data[:8])
    rows = data[8:]
    reads = [int(l.split()[-1]) for l in lines if l.startswith('P worker read_bytes')]
    snapshots = [ast.literal_eval(l.split(' ', 1)[1]) for l in lines if l.startswith(('before {', 'after {'))]
    if forced:
        assert len(reads) == len(snapshots) == 10
        assert lines.count('L1/L2 flushed. Mooncake Store retained.') == 5
    active = 0
    for i, prefix in enumerate([118784]*4+[114688]):
        wave = [x for x in rows if x['stage']=='measure-'+str(i+1)]
        assert sorted(x['rank'] for x in wave) == list(range(8))
        for x in wave:
            assert x['cached_tokens']==prefix and x['storage_backend']=='MooncakeStore'
            assert x['host']==0 and x['storage']==(prefix if forced else 0)
            assert x['device']==(0 if forced else prefix)
        active += max(x['t1'] for x in wave)-min(x['t0'] for x in wave)
        print(i+1, prefix, round(mean(x['ttft_ms'] for x in wave),2),end=' ')
        if forced:
            before, after = snapshots[2*i:2*i+2]
            assert before['master_allocated_bytes']==0 and before['master_allocated_file_size_bytes']>0
            assert before['sglang:num_running_reqs']==before['sglang:num_queue_reqs']==0
            k='sglang:storage_prefetch_hit_tokens_total'
            assert after[k]-before[k]==8*prefix
            assert reads[2*i+1]>reads[2*i]
            print(after[k]-before[k], reads[2*i+1]-reads[2*i], end='')
        print()
    if forced:
        print("worker read_bytes delta",sum(reads[1::2])-sum(reads[::2]))
    assert sum(x['cached_tokens'] for x in rows)==4718592
    avg = mean(x['ttft_ms'] for x in rows)
    assert avg<7000 and json.loads(lines[-1])['target_met']
    wall = max(x['t1'] for x in rows)-min(x['t0'] for x in rows)
    print(filename, 'mean TTFT / E2E', avg,mean(x['e2e_ms'] for x in rows))
    for name,t in [('active',active),('wall',wall)]:
        print(name, 'seconds, input, uncached input, output (tok/s)',t,5242880/t,524288/t,40/t)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3:
        raise SystemExit('Use python3 verify10.py aligned10.log forced10.log without -O')
    check(sys.argv[1], False)
    check(sys.argv[2], True)

