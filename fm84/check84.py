import json, sys, subprocess, collections
from pathlib import Path
from urllib.request import urlopen


def run(mode):
    cmd = (
        ["python3", "-I", "-u", "oracle.py"]
        if mode == "order"
        else ["python3", "-I", "-u", "cold.py", mode, "1"]
    )
    print(">", " ".join(cmd), flush=True)
    sums = collections.defaultdict(list)
    with (
        Path("/out/" + mode + ".jsonl").open("w") as dst,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p,
    ):
        for line in p.stdout:
            rec = json.loads(line)
            print(line, end="", file=dst, flush=True)
            key = rec.get("tag", rec.get("name"))
            if mode == "smoke":
                print(
                    f"{key:16} {rec['expected']:12} {rec['text'].strip()[:18]:18} {rec.get('first_ms', 0):8.1f} ms   {rec['ok']}",
                    flush=True,
                )
            if not rec.get("finish"):
                raise RuntimeError(rec.get("error", "no response"))
            sums[key].append(rec)
        assert p.wait() == 0
    print("case              exact        finished      cached input tokens")
    for k, v in sums.items():
        print(
            f"{k:16}  {sum(r['ok'] for r in v):2}/{len(v):<3}       {sum(r['finish'] == 'stop' for r in v):2}/{len(v):<3}        {sum(r['usage']['prompt_tokens_details']['cached_tokens'] for r in v)}",
            flush=True,
        )
    print("")


with urlopen("http://127.0.0.1:30361/v1/models") as r:
    print("model", json.load(r)["data"][0]["id"])
for mode in sys.argv[1:]:
    if mode == "smoke":
        print("task             expected     generated              TTFT       match")
    run(mode)
