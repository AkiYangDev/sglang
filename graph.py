import os, re, collections, json
from pathlib import Path

path = Path("/out")
log = (path / (os.environ["TAG"] + ".log")).read_text(errors="replace")
matches = re.findall(
    r"DP(\d+) TP\d+ EP\d+ [^\n]*Decode batch, #running-req: (\d+),.*?npu graph: (True|False)",
    log,
)
print("Decode log samples from SGLang")
print("rank    requests    npu_graph     log lines")
for (rank, bs, graph), count in sorted(collections.Counter(matches).items()):
    print(f"{rank:>4} {bs:>10} {graph:>12} {count:>13}")
print(
    "Chat responses, HTTP 200:", log.count('POST /v1/chat/completions HTTP/1.1" 200 OK')
)
for n in (1, 2):
    if (path / f"bench{n}.jsonl").exists():
        rows = [
            x
            for r in map(
                json.loads, (path / f"bench{n}.jsonl").read_text().splitlines()
            )
            for x in r["rows"]
        ]
        print(
            f"bench{n}: measured={len(rows)} cached={sum(r['cached'] for r in rows)} generated={sum(r['output'] for r in rows)}"
        )
assert any(g == "True" for _, _, g in matches)
