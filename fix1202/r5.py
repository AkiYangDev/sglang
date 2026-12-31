from pathlib import Path
import zipfile, hashlib, json, sys
for tag in sys.argv[1:]:
    root=Path(tag)
    ranks=json.loads(zipfile.ZipFile(root/'ranks.zip').read('ranks.json'))
    rec=next(r for r in ranks if r['stage']=='prefill' and r['rank']==5)
    with zipfile.ZipFile(root/'rank5.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for meta in root.glob('profile/*/profiler_info_5.json'):
            out=meta.parent/'ASCEND_PROFILER_OUTPUT'
            trace=out/'trace_view.json'
            if hashlib.sha256(trace.read_bytes()).hexdigest()!=rec['trace_sha256']:continue
            for p in [trace,out/'kernel_details.csv',out/'op_statistic.csv']:
                if p.exists():z.write(p,'prefill/ASCEND_PROFILER_OUTPUT/'+p.name)
        assert len(z.namelist())>=2
