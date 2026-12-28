"""Give short boundary probes a 12 second read timeout, including the first SSE event."""

import runpy
import sys
from pathlib import Path
from urllib.request import urlopen

scope = runpy.run_path("/work/limits.py")
scope["send"].__globals__["urlopen"] = lambda req, timeout: urlopen(req, timeout=12)
group = scope["group"]

with Path("/out", sys.argv[1] + ".jsonl").open("x") as f:
    print("case    C  pass  input   out seconds  TTFT per request (ms)", flush=True)
    for i, (p, l) in enumerate(
        [(7935, 128), (7936, 128), (7936, 127), (7936, 256), (220, 16)]
    ):
        group(f, "one", 1, l, p, p - 220, index=i)
