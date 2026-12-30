import json, os, time, sys
from pathlib import Path
import requests
from client import batch


def flush():
    h = {"Authorization": "Bearer " + os.environ["SGLANG_ADMIN_API_KEY"]}
    for i in range(20):
        r = requests.post("http://127.0.0.1:30168/flush_cache", headers=h, timeout=30)
        if r.ok:
            return
        time.sleep(0.5)
    raise RuntimeError(r.status_code)


def run():
    root = Path(sys.argv[1])
    batch(259, 12, 881)
    batch(256, 12, 882)
    for trial in range(2):
        flush()
        with (root / f"pass{trial}.jsonl").open("x") as f:
            for length, seed in [
                (256, 900),
                (256, 901),
                (256, 902),
                (259, 903),
                (259, 904),
                (259, 905),
            ]:
                out = batch(length, 12, seed)
                f.write(json.dumps(out) + "\n")
    print("REPEAT DONE", flush=True)


if __name__ == "__main__":
    run()
