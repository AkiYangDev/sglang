import os, time
import requests


def flush():
    h = {"Authorization": "Bearer " + os.environ["SGLANG_ADMIN_API_KEY"]}
    for i in range(20):
        r = requests.post("http://127.0.0.1:30168/flush_cache", headers=h, timeout=30)
        if r.ok:
            return
        time.sleep(0.5)
    raise RuntimeError(r.status_code)
