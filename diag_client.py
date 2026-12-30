from pathlib import Path
from client import batch
from repeat import flush
import sys, json, os

root = Path(sys.argv[1])
for mode in ("compare", "native", "fp32", "rounded", "fused"):
    flush()
    f = root / "mode"
    f.write_text(mode)
    if mode == "compare":
        batch(256, 1, 1558)
        continue
    with (root / (mode + ".jsonl")).open("x") as file:
        for seed in range(1558, 1570):
            file.write(json.dumps(batch(256, 1, seed)) + "\n")
print("DIAG DONE", flush=True)
