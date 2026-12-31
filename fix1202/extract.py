"""Collect the device stream between RmsNorm and MhcPost, plus the exact rank-0 trace."""
import csv, hashlib, json, re, sys, zipfile
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

root=Path(sys.argv[1])
stats=[]
def start(r):
    return D(r['Start Time(us)'].strip())
def us(r):
    return D(r['Duration(us)'])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def op(r):
    return r['Type']
def mega(r):
    return re.search('mega_?moe',op(r),re.I)
def read(tab,archive):
    directory=tab.parent
    trace=directory/'trace_view.json'
    rank=int(next(directory.parent.glob('profiler_info_*.json')).stem.split('_')[-1])
    with tab.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    markers=re.findall(rb'"name"\s*:\s*"(step\[[^]]+\])"',trace.read_bytes())
    markers=[x.decode() for x in markers]
    stage='decode' if any("DECODE" in x for x in markers) else 'prefill'
    kernels=sorted((r for r in rows if mega(r)),key=start)
    if not markers and kernels:stage='decode' if kernels[0]['OP State']=='static' else 'prefill'
    if rank==0:
        for p in [tab,trace,directory/'op_statistic.csv']:
            if p.is_file():
                archive.write(p,stage+'/ASCEND_PROFILER_OUTPUT/'+p.name)
    streams=sorted(set(r['Stream ID'] for r in kernels))
    print(stage,rank,Counter(markers),len(kernels),streams,flush=True)
    sample=dict(rank=rank,stage=stage,steps=markers,kernels=len(kernels),streams=streams,
        types=Counter(op(x) for x in rows),csv_sha256=sha(tab),trace_sha256=sha(trace),calls=[])
    for stream in streams:
        lane=sorted([r for r in rows if r["Stream ID"]==stream],key=start)
        for i,r in enumerate(lane):
            if not mega(r):continue
            left=next((j for j in range(i-1,max(-1,i-60),-1) if op(lane[j])=="RmsNorm"),None)
            right=next((j for j in range(i+1,min(i+60,len(lane))) if op(lane[j])=="MhcPost"),None)
            call=dict(name=r['Name'],kernel_us=float(us(r)),stream=stream,
                timestamp_ns=str(int(start(r)*1000)),type=op(r),state=r['OP State'])
            if left is not None and right is not None:
                section=lane[left+1:right]
                call.update(span_us=float(start(lane[right])-start(lane[left])-us(lane[left])),
                    ops=[op(x) for x in section],durations_us=[float(us(x)) for x in section],
                    left_ns=str(int((start(lane[left])+us(lane[left]))*1000)),
                    right_ns=str(int(start(lane[right])*1000)))
            sample['calls'].append(call)
    stats.append(sample)

with zipfile.ZipFile(root/'rank0.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
    for tab in sorted((root/'profile').rglob('kernel_details.csv')):
        read(tab,archive)
with zipfile.ZipFile(root/'ranks.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
    archive.writestr('ranks.json',json.dumps(stats,separators=(',',':')))
assert sorted((s['stage'],s['rank']) for s in stats)==[(stage,r) for stage in ('decode','prefill') for r in range(8)]
print('verified 8+8')
