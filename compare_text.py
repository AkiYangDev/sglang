import collections
import hashlib
import re
import subprocess
from pathlib import Path

parts = collections.defaultdict(list)
for p in (Path.home() / ".cache/sglang/triton").glob("*/_engram_gate_kernel.cubin"):
    ir = p.with_suffix(".ttir").read_text().splitlines()[0]
    if str(Path.cwd()) not in ir:
        continue
    name = "patch" if "test_pr_kernel.py" in ir else "base"
    data = subprocess.check_output(
        ["readelf", "-SW", str(p)], stderr=subprocess.DEVNULL
    ).decode()
    off, size = [
        int(x, 16)
        for x in re.search(
            r"\] \.text\._engram_gate_kernel +PROGBITS +\w+ +(\w+) +(\w+)", data
        ).groups()
    ]
    parts[name].append(hashlib.sha256(p.read_bytes()[off : off + size]).hexdigest())
for name, keys in parts.items():
    print(name, len(keys), len(set(keys)), sorted(keys))
print(
    "identical",
    sorted(parts["base"]) == sorted(parts["patch"]) and len(parts["base"]) == 12,
)
