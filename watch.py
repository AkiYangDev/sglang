import subprocess, re, time, sys, pathlib, json
d=pathlib.Path(sys.argv[1])
while not (d/'rc').exists():
    if (d/'progress.log').exists() and 'READY' in (d/'progress.log').read_text(errors="replace"):
        break
    time.sleep(1)
with (d/'memory.jsonl').open('w') as f:
    while not (d/'rc').exists():
        if (d/'terminal.log').exists() and "PROFILE " in (d/'terminal.log').read_text():
            break
        t=time.time()
        out=subprocess.check_output(['npu-smi','info'],text=True)
        vals=[int(x) for x in re.findall(r'(\d+)\s*/\s*98304\s*\|',out)]
        print(json.dumps(dict(start=t,end=time.time(),hbm_mb=vals)),file=f,flush=True)
        time.sleep(.6)
