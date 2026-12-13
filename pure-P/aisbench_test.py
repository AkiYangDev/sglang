"""Run native AISBench on the bundled 128K/1 normal dataset."""
import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import requests
from mmengine.config import Config

ROOT = Path(__file__).resolve().parent
DATA_SHA = "cd2cb7b27e64c6c4a51679938a189782a2f5e48d1adbe34cfa8852529d5811cd"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_len", type=int, default=131072, choices=[131072])
    p.add_argument("--output_len", type=int, default=1, choices=[1])
    p.add_argument("--data_num", type=int, default=12)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--request_rate", type=float, default=0.8)
    p.add_argument("--dataset_type", default="normal", choices=["normal"])
    p.add_argument("--dp", type=int, default=8, help="Expected SGLang attention DP")
    a = p.parse_args()
    if not 1 <= a.concurrency <= a.data_num or not 0 <= a.request_rate < float("inf"):
        p.error("Check concurrency, data_num and request_rate")

    cfg = Config.fromfile(str(ROOT / "p.py"))
    model = cfg.models[0]
    if os.environ.get("MODEL_PATH"):
        model.path = str(Path(os.environ["MODEL_PATH"]).resolve())
    if not Path(model.path).is_dir():
        p.error("Set MODEL_PATH or link ./tokenizer to the model directory")
    src = Path(cfg.datasets[0].path).read_bytes()
    if hashlib.sha256(src).hexdigest() != DATA_SHA:
        p.error("normal.jsonl checksum mismatch")

    base = f"http://{model.host_ip}:{model.host_port}"
    res = requests.get(base + "/server_info", timeout=15)
    res.raise_for_status()
    info = res.json()
    dp = info.get("attn_dp_size", info.get("dp_size"))
    if dp != a.dp:
        p.error(f"Expected attention DP {a.dp}, server reports {dp}")
    if info.get("disable_radix_cache") is not True:
        p.error("Pure P requires --disable-radix-cache for this repeated input")

    rows = src.splitlines(keepends=True)
    for row in rows[:2]:
        msg = dict(role="user", content=json.loads(row)["question"])
        r = requests.post(base + "/v1/tokenize", timeout=45,
                          json=dict(model=model.model, messages=[msg]))
        r.raise_for_status()
        if r.json()["count"] != a.input_len:
            p.error("Server chat template or tokenizer changed the input length")

    out = ROOT / "outputs" / datetime.now().strftime("p_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    if a.data_num != len(rows):
        data = out / "normal.jsonl"
        with data.open("wb") as f:
            for i in range(a.data_num):
                f.write(rows[i % 2])
        cfg.datasets[0].path = str(data)

    model.batch_size = a.concurrency
    model.request_rate = a.request_rate
    model.max_out_len = a.output_len
    config = out / "run_config.py"
    cfg.dump(str(config))
    cmd = ["ais_bench", str(config), "--mode", "perf", "--num-warmups", "0",
           "--debug", "--work-dir", str(out)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
