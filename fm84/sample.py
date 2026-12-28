import subprocess, time, json, sys
from pathlib import Path

tag = sys.argv[1]
cid = Path(tag + ".cid").read_text().strip()
while subprocess.getoutput("docker inspect -f '{{.State.Running}}' " + cid) == "true":
    t = time.time()
    s = subprocess.check_output(["npu-smi", "info"], text=True)
    mem = [int(l.split()[-4]) for l in s.splitlines() if "98304" in l and "/" in l][:4]
    print(json.dumps([t, mem]), flush=True)
    time.sleep(2)
