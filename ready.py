import json, re, os
from pathlib import Path
from urllib.request import urlopen

tag = os.environ["TAG"]
text = Path("/out/" + tag + ".log").read_text(errors="replace")
print("TP   EP    used by weights (GB)    free after load (GB)    load (s)")
for tp, ep, elapsed, free, used in sorted(
    re.findall(
        r"TP(\d) EP(\d).*?Load weight end. elapsed=([\d.]+) s, .*?avail mem=([\d.]+) GB, mem usage=([\d.]+) GB",
        text,
    )
):
    print(
        f"{tp}    {ep}            {used:>6}                   {free:>5}             {elapsed:>6}"
    )
for row in re.findall(r"\[engram_offload\] pool init: (.*) store=", text):
    print(
        row.split(" (")[0]
        + "  "
        + row[row.index("world=") :].replace(" owners=[0, 1, 2, 3]", "")
    )
print("Engram pool chunks ready:", text.count("pool chunk ready"))
print(
    "ViT fusion requested:",
    "SGLANG_NPU_VIT_FUSION=1" in Path("/work/serve.sh").read_text(),
)
print(
    "Missing ViT operator warnings:",
    text.count("needs sgl-kernel-npu with vision operators"),
)
s = [json.loads(x) for x in Path("/out/" + tag + ".samples").read_text().splitlines()]
print("HBM sampled (MiB)    NPU0    NPU1    NPU2    NPU3")
for label, v in [
    ("last", s[-1]["hbm_mib"]),
    ("peak", list(map(max, zip(*(x["hbm_mib"] for x in s))))),
]:
    print(f"{label:18}" + "".join(f"{n:8}" for n in v))
with urlopen("http://127.0.0.1:30361/v1/models") as r:
    print("GET /v1/models", r.status, json.load(r)["data"][0]["id"])
