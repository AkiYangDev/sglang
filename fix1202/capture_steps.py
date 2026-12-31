"""Separate batch for MindStudio, only after the timed workload."""
import os, random, time, sys, requests
from pathlib import Path

def capture(path):
    url = "http://127.0.0.1:30178"
    import asyncio
    from control import control
    try:
        asyncio.run(control(path))
    except Exception as err:
        print("control error",str(err)[:220],flush=True)
    out = path.resolve()/"profile"
    rng = random.Random(61682)
    inputs = [rng.choices(range(1000,20000),k=16384) for _ in range(16)]
    r=requests.post(url+"/start_profile",
        headers={"Authorization":"Bearer "+os.environ["SGLANG_ADMIN_API_KEY"]},
        json=dict(output_dir=str(out),num_steps=5,profile_by_stage=True,
                  with_stack=False,record_shapes=False),timeout=180)
    r.raise_for_status()
    print("PROFILE",r.status_code,"steps=5 by_stage=1 16 x 16384/128")
    r=requests.post(url+"/generate",json=dict(input_ids=inputs,
        sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True),
        stream=False),timeout=900)
    r.raise_for_status()
    data=r.json()
    assert len(data)==16
    for row in data:
        m=row["meta_info"]
        assert (m["prompt_tokens"],m["completion_tokens"],m["cached_tokens"])==(16384,128,0)
    print("PROFILE completed 16/16 cached_tokens=0 (not timed)")
    for _ in range(150):
        files=[f for f in out.rglob("trace_view.json") if (f.parent/"kernel_details.csv").is_file() and f.stat().st_size>10000]
        if len(files)>=16:
            time.sleep(5)
            print("PROFILE traces with kernel_details.csv:",len(files))
            return
        time.sleep(3)
    raise RuntimeError(f"Incomplete profile export: {len(files)}")

if __name__=="__main__":
    capture(Path(sys.argv[1]))
