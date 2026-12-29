"""Read only vision tensor byte ranges from the 1214 checkpoint."""
import os
import json
import hashlib
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/{REV}/"
cache = Path(os.environ.get("DEV_DOWNLOADS", ".")) / "cache" / ("vision-" + REV[:10])
cache.mkdir(parents=True, exist_ok=True)


def part(i, a, b):
    url = URL + f"model-{i:05}-of-00048.safetensors"
    for attempt in range(4):
        try:
            req = Request(url, headers={"Range": f"bytes={a}-{b-1}"})
            with urlopen(req, timeout=55) as r:
                assert r.status == 206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b-1}/")
                data = r.read(b-a)
                assert len(data) == b-a
                return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def fetch(i):
    idx = cache / f"{i}.json"
    target = cache / f"{i}.bf16"
    if target.exists() and idx.exists():
        return
    start = part(i, 0, 65536)
    head = int.from_bytes(start[:8], "little") + 8
    if head > len(start):
        start += part(i, len(start), head)
    items = {k:v for k,v in json.loads(start[8:head]).items()
             if k.startswith(("vision.", "aligner.", "image_"))}
    assert len(items) == (7 if i == 1 else 3 if i == 2 else 8)
    a, b = min(v["data_offsets"][0] for v in items.values()), max(v["data_offsets"][1] for v in items.values())
    assert b-a == sum(v["data_offsets"][1]-v["data_offsets"][0] for v in items.values())
    assert b-a <= 148030088
    for v in items.values():
        assert v["dtype"] == "BF16"
        v["data_offsets"] = [o-a for o in v["data_offsets"]]
    with target.with_suffix(".tmp").open("wb") as f:
        step = 32 * 1024**2
        for p in range(a,b,step):
            f.write(part(i,head+p,head+min(p+step,b)))
    target.with_suffix(".tmp").replace(target)
    idx.write_text(json.dumps(items, sort_keys=True))
    print(i, b-a, flush=True)


def digest(i):
    return hashlib.sha256((cache / f"{i}.json").read_bytes() + (cache / f"{i}.bf16").read_bytes()).hexdigest()


if __name__ == "__main__":
    ids = list(range(3,35)) + [2,1]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,ids))
    hashes = {str(i):digest(i) for i in ids}
    file = Path("hashes.json")
    if file.exists():
        assert hashes == json.loads(file.read_text())
    else:
        file.write_text(json.dumps(hashes,indent=2))
