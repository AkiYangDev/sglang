#!/usr/bin/env python3
"""On the dedicated P instance only. Retain file objects and clear L1/L2."""
import os, sys, urllib.request, time, json, re, ctypes
from pathlib import Path

url='http://'+os.environ['P_HOST']+':'+os.environ.get('P_PORT','31151')
path=Path(os.environ.get('L3_DIR','l3')).resolve(strict=True)
key=Path('admin.key').read_text().strip()
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(endpoint, method='GET'):
    req=urllib.request.Request(url+endpoint, method=method, headers={'Authorization':'Bearer '+key})
    with http.open(req,timeout=70) as r:
        return r.read().decode()
def stats():
    lines=call('/metrics').splitlines()
    return {name:sum(float(l.split()[-1]) for l in lines if l.startswith('sglang:'+name+'{')) for name in
        ('backuped_tokens_total','storage_prefetch_hit_tokens_total','prefetched_tokens_total','num_running_reqs','num_queue_reqs')}
def files():
    return [x for x in path.glob('*.bin') if x.is_file() and not x.is_symlink()]
s=stats()
ff=files()
print('P only',len(ff),'objects',s,flush=True)
if not ff or s['num_running_reqs'] or s['num_queue_reqs']: sys.exit('P busy or L3 empty')
if 'clear-local' not in sys.argv: sys.exit(0)
time.sleep(3)
if s!=stats() or len(files())!=len(ff):sys.exit('storage still changing')
result=call('/flush_cache?timeout=30','POST')
if not result.startswith('Cache flushed'):sys.exit(result[:120])
print('L1/L2 flushed, retaining L3',flush=True)
size=0
for f in ff:
    with f.open("rb") as fd:
        size+=os.fstat(fd.fileno()).st_size
        if 'cold-files' in sys.argv:
            os.fsync(fd.fileno())
            os.posix_fadvise(fd.fileno(),0,0,os.POSIX_FADV_DONTNEED)
print('retained L3 files',len(ff),'bytes',size,'requested local file eviction', 'cold-files' in sys.argv)
