"""Separate 256/128 follow-up batches, run only on the updated stack and 1202 port."""
import sys
import json
from pathlib import Path
from client import batch

with (Path(sys.argv[1]) / "extra.jsonl").open("x") as f:
    for start in (1900, 2900):
        batch(256, 128, start-1)
        for seed in range(start, start+12):
            f.write(json.dumps(batch(256, 128, seed))+"\n")
            f.flush()
