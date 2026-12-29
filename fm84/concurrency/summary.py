import json
import re
import sys
from pathlib import Path
from statistics import median


def summarize(path, memory):
    batch = json.loads(path.read_text())
    rows = batch["rows"]
    count = batch["c"]
    assert len(rows) == count
    for row in rows:
        assert row["finish"] == "length" and row["cached"] == 0
        assert (row["prompt"], row["output"]) == (4096, 1024)

    log = path.with_suffix(".events").read_text()
    decode = [int(v) for v in re.findall(r"Decode batch, #running-req: (\d+)", log)]
    kv = [int(v) for v in re.findall(r"#full token: (\d+)", log)]
    assert decode, path
    start = min(r["start"] for r in rows)
    end = max(r["end"] for r in rows)
    free = min(size for ts, size in memory if start <= ts <= end)
    ttft = [r["ttft_ms"] / 1000 for r in rows]
    overlap = min(r["end"] for r in rows) - max(
        r["start"] + r["ttft_ms"] / 1000 for r in rows
    )
    tpot = median(r["tpot_ms"] for r in rows)
    e2e = median(r["e2e_ms"] for r in rows) / 1000
    elapsed = batch["seconds"]
    rate = sum(r["output"] for r in rows) / elapsed
    print(
        f"{path.stem} {count} {max(decode)} {decode.count(count)}/{len(decode)} "
        f"{overlap:.2f} {median(ttft):.2f} {max(ttft):.2f} {tpot:.2f} "
        f"{e2e:.2f} {elapsed:.2f} {rate:.2f} {free:.0f} {max(kv)}"
    )


if __name__ == "__main__":
    print(
        "run C peak full/samples overlap_s ttft50_s ttftMax_s tpot50_ms e2e50_s group_s tok/s free_MiB max_KV"
    )
    for folder in sys.argv[1:]:
        root = Path(folder)
        memory = []
        for rank in range(4):
            for line in (root / f"peak{rank}.tsv").read_text().splitlines():
                fields = line.split()
                memory.append((float(fields[0]), int(fields[-2]) / 2**20))
        for path in sorted(root.glob("*.jsonl")):
            summarize(path, memory)
