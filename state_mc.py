"""Isolated P instance only. Verify warm keys have left Mooncake DRAM before measuring."""
import sys, os, time, re, json, urllib.request
from pathlib import Path
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
p = 'http://' + os.environ['P_HOST'] + ':31151'
m = 'http://127.0.0.1:31483/metrics'
def fetch(url, admin=False):
    request = urllib.request.Request(url)
    if admin:
        request.method='POST'
        request.add_header('Authorization','Bearer '+Path('admin.key').read_text().strip())
    with http.open(request,timeout=60) as resp:
        return resp.read().decode()
def collect():
    stats={}
    for url, keys in [
        (m, ['master_allocated_bytes','master_allocated_file_size_bytes','master_key_count','master_offload_enqueued_total','master_offload_completed_total']),
        (p+'/metrics',['sglang:'+x for x in ['num_running_reqs','num_queue_reqs','backuped_tokens_total','storage_prefetch_hit_tokens_total']])
    ]:
        lines=fetch(url).splitlines()
        for k in keys:
            vals=[float(l.split()[-1]) for l in lines if l.startswith((k+'{',k+' '))]
            if not vals and k=='sglang:storage_prefetch_hit_tokens_total' and sys.argv[1]=='prime-clear':
                stats[k]='NOT_OBSERVED'
                continue
            if not vals:raise RuntimeError('Missing '+k)
            stats[k]=int(sum(vals))
    return stats
def flush():
    prev=None
    for _ in range(120):
        s=collect()
        if s['sglang:num_running_reqs'] or s['sglang:num_queue_reqs']:raise RuntimeError('busy')
        if s!=prev: print(s,flush=True)
        if s==prev and s['master_key_count'] and not s['master_allocated_bytes'] and s['master_allocated_file_size_bytes']>0:break
        prev=s
        time.sleep(2)
    else: raise RuntimeError('Store still contains memory replicas or missing disk data')
    result=fetch(p+'/flush_cache?timeout=30', True)
    if not result.startswith('Cache flushed'):raise RuntimeError(result[:100])
    print('L1/L2 flushed. Mooncake Store retained.')
    s2=collect()
    assert s2['master_key_count']==s['master_key_count'] and not s2['master_allocated_bytes']
    files=list(Path(os.environ['L3_DIR']).glob('rank_*/*.bucket'))
    assert files
    for x in files:
        with x.open('rb') as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    print('bucket_count',len(files),'bytes',sum(x.stat().st_size for x in files))
def io():
    pids=set(re.findall(r'DP\d+ TP\d+ EP\d+ PID(\d+)',Path(sys.argv[2]).read_text(errors='replace')))
    assert len(pids)==8,pids
    print('P worker read_bytes',sum(int(re.search(r'^read_bytes: (\d+)',Path('/proc',pid,'io').read_text(),re.M)[1]) for pid in pids))
if __name__=='__main__':
    if sys.argv[1] in ('flush','prime-clear'):flush()
    print(collect())
    io()
