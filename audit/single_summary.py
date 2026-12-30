from pathlib import Path
import json
from statistics import median

ranks = [[*json.loads(Path(f"single-{r}.json").read_text())] for r in range(8)]
assert all(len(rank) == 144 for rank in ranks)
by_key = {}
for group in zip(*ranks):
    keys = {(g["mode"], g["bits"], g["trial"]) for g in group}
    assert len(keys) == 1
    key = keys.pop()
    assert key not in by_key
    by_key[key] = [max(g[name] for g in group) for name in ["wall", "enqueue"]]
print("path, A8 wall, A4 wall, savings %, wins/12, A8 enqueue, A4 enqueue (us)")
for k in ["eager", "quant_graph", "moe_graph", "full_graph", "moe_only", "quant_only"]:
    times = [[by_key[k, i, j] for j in range(12)] for i in (8, 4)]
    a, b = [[median(x) for x in zip(*t)] for t in times]
    print(
        k,
        round(a[0], 3),
        round(b[0], 3),
        round(100 * (1 - b[0] / a[0]), 2),
        sum(y[0] < x[0] for x, y in zip(*times)),
        round(a[1], 3),
        round(b[1], 3),
    )
