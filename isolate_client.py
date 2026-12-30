import sys, json
from pathlib import Path
from client import batch
from repeat import flush

root = Path(sys.argv[1])
for m in ["fused", "native", "copy", "w", "ids", "tiny", "large", "again", "audit"]:
    flush()
    (root / "mode").write_text("fused" if m == "again" else m)
    print("mode", m, flush=True)
    with (root / f"{m}.jsonl").open("x") as f:
        for seed in range(1558, 1559 if m == "audit" else 1570):
            print(json.dumps(batch(256, 1, seed)), file=f, flush=True)
print("DONE")
