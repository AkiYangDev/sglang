import subprocess, time, datetime, pathlib, json
from pathlib import Path

while True:
    t = datetime.datetime.now(datetime.timezone.utc).isoformat()
    s = subprocess.check_output(["npu-smi", "info"], text=True)
    mem = [int(l.split()[-4]) for l in s.splitlines() if "98304" in l and "/" in l]
    available = (
        int(
            next(
                l
                for l in Path("/proc/meminfo").read_text().splitlines()
                if "MemAvailable" in l
            ).split()[1]
        )
        // 1024
    )
    alive = (
        subprocess.getoutput('docker inspect -f "{{.State.Running}}" ds1214-fm4')
        == "true"
    )
    print(
        json.dumps(
            dict(utc=t, hbm_mib=mem[:4], host_available_mib=available, active=alive)
        ),
        flush=True,
    )
    if not alive:
        break
    time.sleep(4)
